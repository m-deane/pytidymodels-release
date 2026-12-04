"""Optional group dimension: constructors, align(), DivergencePanel, and the ungrouped no-op."""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals import (
    AlignmentError,
    DivergencePanel,
    ForwardCurve,
    Settlements,
    VintagedForecast,
    align,
)
from py_signals.exceptions import ConfigurationError
from py_signals.tidymodels import signal_ic
from test_signals._dimensions_support import build_inputs, monthly_frames


@pytest.fixture(scope="module")
def frames():
    f, w, s = monthly_frames(groups=["A", "B"])
    return tuple(x.rename(columns={"group": "series"}) for x in (f, w, s))


@pytest.mark.parametrize(
    "fn",
    [
        VintagedForecast.from_dataframe,
        VintagedForecast.from_long_dataframe,
        ForwardCurve.from_dataframe,
        ForwardCurve.from_long_dataframe,
        Settlements.from_dataframe,
    ],
)
def test_constructors_take_group_col(fn):
    assert inspect.signature(fn).parameters["group_col"].default is None


def test_grouped_align_matches_each_series_alone(frames):
    f, w, s = frames
    vf, fc, st = build_inputs(f, w, s, group_col="series")
    assert vf.is_grouped and fc.is_grouped and st.is_grouped
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel = align(vf, fc, st)
    df = panel.to_dataframe()
    assert set(df.group) == {"A", "B"} and len(df) == len(f)
    ic = signal_ic(panel)
    key = ["observation_date", "target_period"]
    for g in ("A", "B"):
        one = [x[x.series == g].drop(columns="series") for x in (f, w, s)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = align(*build_inputs(*one)).to_dataframe().sort_values(key).reset_index(drop=True)
        got = df[df.group == g].drop(columns="group").sort_values(key).reset_index(drop=True)
        pd.testing.assert_frame_equal(got[ref.columns], ref, check_dtype=False)
        ref_ic = signal_ic(DivergencePanel(ref, validate=False))["value"].iloc[0]
        assert np.isclose(ic.loc[ic.group == g, "value"].iloc[0], ref_ic)


def test_group_survives_filtering(frames):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        panel = align(*build_inputs(*frames, group_col="series"))
    mid = panel.to_dataframe().observation_date.median()
    assert "group" in panel.as_of(mid).to_dataframe().columns
    assert "group" in panel.at_horizon(1).to_dataframe().columns


def test_one_sided_group_is_refused(frames):
    f, w, s = frames
    vf, _, _ = build_inputs(f, w, s, group_col="series")
    plain_fc = ForwardCurve.from_dataframe(
        w[w.series == "A"].drop(columns="series"),
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    with pytest.raises(AlignmentError, match="group"):
        align(vf, plain_fc)


def test_explicit_match_on_must_keep_the_group_key(frames):
    vf, fc, _ = build_inputs(*frames, group_col="series")
    with pytest.raises(AlignmentError, match="group"):
        align(vf, fc, match_on=["observation_date", "target_period"])


def test_grouped_settlements_need_grouped_inputs(frames):
    f, w, s = frames
    plain = [x[x.series == "A"].drop(columns="series") for x in (f, w)]
    vf = VintagedForecast.from_dataframe(plain[0], data_vintage="data_vintage")
    fc = ForwardCurve.from_dataframe(
        plain[1],
        observation_date="observation_date",
        target_period="target_period",
        value_col="value",
    )
    st = Settlements.from_dataframe(
        s,
        settlement_period="settlement_period",
        value_col="settlement_value",
        group_col="series",
    )
    with pytest.raises(AlignmentError, match="group"):
        align(vf, fc, st)


def test_ungrouped_settlements_are_broadcast_to_every_group(frames):
    f, w, s = frames
    vf, fc, _ = build_inputs(f, w, s, group_col="series")
    one = s[s.series == "A"].drop(columns="series")
    st = Settlements.from_dataframe(
        one, settlement_period="settlement_period", value_col="settlement_value"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = align(vf, fc, st).to_dataframe()
    assert len(df) == len(f) and set(df.group) == {"A", "B"}
    m0 = df[df.relative_horizon == 0]
    a = m0[m0.group == "A"].set_index("target_period").settlement_value
    b = m0[m0.group == "B"].set_index("target_period").settlement_value
    pd.testing.assert_series_equal(a, b, check_names=False)


def test_settlements_unique_per_group_and_get_settlement_guard(frames):
    _, _, s = frames
    st = Settlements.from_dataframe(
        s,
        settlement_period="settlement_period",
        value_col="settlement_value",
        group_col="series",
    )
    assert st.n_rows == len(s)
    with pytest.raises(ConfigurationError, match="ambiguous"):
        st.get_settlement("2022-01")
    dup = pd.concat([s, s.iloc[:1]], ignore_index=True)
    with pytest.raises(ConfigurationError, match="Duplicate"):
        Settlements.from_dataframe(
            dup,
            settlement_period="settlement_period",
            value_col="settlement_value",
            group_col="series",
        )


def test_group_col_must_exist_and_not_collide(frames):
    f, _, _ = frames
    with pytest.raises(ConfigurationError, match="nope"):
        VintagedForecast.from_dataframe(f, data_vintage="data_vintage", group_col="nope")
    clash = f.assign(group="x")
    with pytest.raises(ConfigurationError, match="already has a different 'group'"):
        VintagedForecast.from_dataframe(clash, data_vintage="data_vintage", group_col="series")


def test_ungrouped_inputs_ignore_an_incidental_group_column(frames):
    """A 'group' column that was not declared with group_col= is an ordinary extra column."""
    f, w, s = frames
    a = [x[x.series == "A"].drop(columns="series") for x in (f, w, s)]
    base = [x for x in a]
    noisy_w = base[1].assign(group="whatever")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = align(*build_inputs(*base)).to_dataframe()
        got = align(*build_inputs(base[0], noisy_w, base[2])).to_dataframe()
    pd.testing.assert_frame_equal(ref, got)
    assert "group" not in got.columns
