"""align() records its drop accounting on the panel; filters carry it; other panels report None."""

import re
import warnings

import pandas as pd
import pytest

from py_signals import DivergencePanel, align
from test_signals._dimensions_support import build_inputs, monthly_frames


@pytest.fixture(scope="module")
def aligned():
    f, w, s = monthly_frames()
    f = f[f.observation_date.dt.strftime("%Y-%m") != f.target_period].copy()  # no M+0 fair values
    f["data_vintage"] = f.observation_date - pd.to_timedelta(
        f.index.to_series().mod(2).map({0: 3, 1: 0}), unit="D"
    )
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        panel = align(*build_inputs(f, w, s), vintage_lag_days=1)
    return f, w, panel, [str(r.message) for r in rec if "dropped" in str(r.message)]


def test_report_counts(aligned):
    f, w, panel, msgs = aligned
    rep = panel.alignment_report
    assert set(rep) == {
        "fundamental_rows",
        "forward_rows",
        "panel_rows",
        "dropped_m0_forward_rows",
        "dropped_vintage_lag_rows",
        "cleared_premature_settlements",
    }
    assert rep["fundamental_rows"] == len(f) and rep["forward_rows"] == len(w)
    assert rep["panel_rows"] == panel.n_rows
    assert rep["dropped_vintage_lag_rows"] == len(f) - panel.n_rows > 0
    assert rep["cleared_premature_settlements"] > 0


def test_report_matches_the_warning(aligned):
    _, _, panel, msgs = aligned
    warned = int(re.search(r"dropped (\d+)", msgs[0]).group(1))
    assert warned == panel.alignment_report["dropped_m0_forward_rows"] == 36


def test_report_is_a_copy(aligned):
    _, _, panel, _ = aligned
    rep = panel.alignment_report
    rep["panel_rows"] = -1
    assert panel.alignment_report["panel_rows"] != -1


def test_transforms_carry_the_report(aligned):
    _, _, panel, _ = aligned
    d = panel.to_dataframe().observation_date.median()
    for view in (
        panel.as_of(d),
        panel.at_horizon(1),
        panel.at_target(panel.target_periods[0]),
        panel.filter_dates(start=d),
        panel.z_score(),
        panel.percentile_rank(),
    ):
        assert view.alignment_report == panel.alignment_report


def test_other_panels_report_none(aligned):
    _, _, panel, _ = aligned
    assert DivergencePanel(panel.to_dataframe(), validate=False).alignment_report is None
    assert DivergencePanel.from_dataframe(panel.to_dataframe()).alignment_report is None
