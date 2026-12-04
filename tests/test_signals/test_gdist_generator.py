"""generate_forward_settlement: backward compatibility, null invariance, decay, settlement convergence."""

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_spec = importlib.util.spec_from_file_location(
    "asof_support", Path(__file__).resolve().parents[1] / "asof_support.py"
)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
G = S.load_generator()


@pytest.fixture(scope="module")
def daily():
    return G.generate_synthetic_data(n_samples=1800, random_seed=42, n_groups=2)


def test_generate_synthetic_data_unchanged(daily):
    assert list(daily.columns[:2]) == ["date", "brent"]
    assert {"group", "target_gasoil_spread_m2m3"} <= set(daily.columns)
    assert not any(c in daily.columns for c in ("forward_price", "settlement"))
    again = G.generate_synthetic_data(n_samples=1800, random_seed=42, n_groups=2)
    pd.testing.assert_frame_equal(daily, again)


def test_null_independent_of_planted_strength(daily):
    a, _ = G.generate_forward_settlement(daily, "null", planted_strength=0.0)
    b, _ = G.generate_forward_settlement(daily, "null", planted_strength=50.0)
    pd.testing.assert_frame_equal(a, b)


def test_variants_differ_only_by_planted_term_and_converge_to_settlement(daily):
    pl, st = G.generate_forward_settlement(daily, "planted", planted_strength=1.0)
    nl, st2 = G.generate_forward_settlement(daily, "null")
    pd.testing.assert_frame_equal(st, st2)
    m = pl.merge(
        nl,
        on=["group", "observation_date", "target_period", "relative_horizon"],
        suffixes=("_p", "_n"),
    )
    diff = m.forward_price_p - m.forward_price_n
    assert np.allclose(diff[m.relative_horizon == 0], 0.0)  # decays to zero at settlement
    assert (diff[m.relative_horizon == 6].abs() > 0).all()
    # forward at M+0 equals the settlement for both variants
    z = pl[pl.relative_horizon == 0].merge(st, on=["group", "target_period"])
    assert np.allclose(z.forward_price, z.settlement)


def test_planted_divergence_shrinks_toward_settlement(daily):
    pl, _ = G.generate_forward_settlement(daily, "planted", planted_strength=1.0)
    mis = (pl.forward_price - pl.expectation).abs().groupby(pl.relative_horizon).mean()
    assert mis.loc[6] > mis.loc[3] > 0
    # mispricing component alone (planted minus null) is monotone in horizon
    nl, _ = G.generate_forward_settlement(daily, "null")
    d = (pl.forward_price - nl.forward_price).abs().groupby(pl.relative_horizon).mean()
    assert d.is_monotonic_increasing and d.loc[0] == pytest.approx(0.0)


def test_point_in_time_shape_and_validation(daily):
    pl, st = G.generate_forward_settlement(daily, "planted")
    assert (pl.observation_date <= pd.to_datetime(pl.target_period + "-01")).all()
    assert pl.observation_date.min() >= daily.date.min().to_period("M").to_timestamp()
    assert st.groupby("group").target_period.nunique().min() >= 36
    with pytest.raises(ValueError):
        G.generate_forward_settlement(daily, "bogus")
