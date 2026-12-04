"""entry_exit_pairs and the opt-in overlap-aware inference columns of signal_ic / convergence_hit_rate."""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from py_signals import DivergencePanel
from py_signals import tidymodels as tm
from py_signals.analysis.inference import (
    block_bootstrap_ci,
    block_bootstrap_pvalue,
    effective_sample_size,
)
from test_signals._dimensions_support import monthly_frames, monthly_panel, build_inputs

BASE = ["group", "metric", "value", "n", "horizon"]
EXTRA = ["p_value", "conf_low", "conf_high", "n_eff"]


@pytest.fixture(scope="module")
def panel():
    return monthly_panel()


def _spearman(z):
    return float(pd.Series(z[:, 0]).corr(pd.Series(z[:, 1]), method="spearman"))


def _mean(z):
    return float(np.mean(z))


def test_entry_exit_pairs_shape_and_count_match_signal_ic(panel):
    for h in (1, 3):
        pairs = tm.entry_exit_pairs(panel, horizon=h)
        assert list(pairs.columns) == ["group", "target_period", "divergence", "move"]
        assert len(pairs) == int(tm.signal_ic(panel, h).n.iloc[0]) >= 20
        assert pairs.target_period.is_monotonic_increasing
        assert (pairs.group == "all").all()


def test_entry_exit_pairs_is_grouped_and_sorted():
    from py_signals import align

    f, w, s = monthly_frames(groups=["B", "A"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = align(*build_inputs(f, w, s, group_col="group"))
    pairs = tm.entry_exit_pairs(p, 2)
    assert list(pairs.group.unique()) == ["A", "B"]
    assert len(pairs) == tm.signal_ic(p, 2).n.sum()
    for _, sub in pairs.groupby("group"):
        assert sub.target_period.is_monotonic_increasing


def test_default_frames_keep_their_shape(panel):
    assert list(tm.signal_ic(panel, 1).columns) == BASE
    assert list(tm.convergence_hit_rate(panel, 1).columns) == BASE


@pytest.mark.parametrize("fn", [tm.signal_ic, tm.convergence_hit_rate])
def test_signature_and_docstring_explain_the_inference(fn):
    sig = inspect.signature(fn).parameters
    for key, default in (
        ("inference", False),
        ("alpha", 0.05),
        ("n_resamples", 2000),
        ("seed", 0),
    ):
        assert sig[key].default == default and sig[key].kind is inspect.Parameter.KEYWORD_ONLY
    doc = inspect.getdoc(fn)
    assert "block bootstrap" in doc and "overlap" in doc


@pytest.mark.parametrize("h", [1, 3])
def test_inference_equals_the_block_bootstrap(panel, h):
    pairs = tm.entry_exit_pairs(panel, h)
    bl = max(1, h)
    ic = tm.signal_ic(panel, h, inference=True, n_resamples=300, seed=3)
    hr = tm.convergence_hit_rate(panel, h, inference=True, n_resamples=300, seed=3)
    assert list(ic.columns) == BASE + EXTRA and list(hr.columns) == BASE + EXTRA
    pd.testing.assert_frame_equal(ic[BASE], tm.signal_ic(panel, h))

    z = pairs[["divergence", "move"]].to_numpy(float)
    row = ic.iloc[0]
    assert np.isclose(
        row.p_value,
        block_bootstrap_pvalue(
            z, _spearman, null_value=0.0, n_resamples=300, block_length=bl, rng=3
        ),
    )
    assert np.allclose(
        [row.conf_low, row.conf_high],
        block_bootstrap_ci(z, _spearman, alpha=0.05, n_resamples=300, block_length=bl, rng=3),
    )
    assert np.isclose(row.n_eff, effective_sample_size(int(row.n), bl))

    ok = (pairs.divergence != 0) & (pairs.move != 0)
    hits = (np.sign(pairs.divergence[ok]) == np.sign(pairs.move[ok])).to_numpy(float)
    hrow = hr.iloc[0]
    assert np.isclose(
        hrow.p_value,
        block_bootstrap_pvalue(
            hits, _mean, null_value=0.5, n_resamples=300, block_length=bl, rng=3
        ),
    )
    assert np.allclose(
        [hrow.conf_low, hrow.conf_high],
        block_bootstrap_ci(hits, _mean, alpha=0.05, n_resamples=300, block_length=bl, rng=3),
    )


def test_inference_is_seeded_and_overlap_widens_the_effective_sample(panel):
    a = tm.signal_ic(panel, 3, inference=True, n_resamples=100, seed=1)
    b = tm.signal_ic(panel, 3, inference=True, n_resamples=100, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert a.n_eff.iloc[0] < a.n.iloc[0]  # overlapping cohorts are fewer than rows


def test_inference_columns_are_nan_where_the_value_is_undefined(panel):
    df = panel.to_dataframe()
    df.loc[df.relative_horizon == 1, "divergence"] = 2.0
    const = DivergencePanel(df, validate=False)
    out = tm.signal_ic(const, 1, inference=True, n_resamples=50)
    assert np.isnan(out.value.iloc[0]) and out.n.iloc[0] > 2
    assert out[EXTRA].isna().all().all()


def test_pooled_row_gets_inference_too():
    from py_signals import align

    f, w, s = monthly_frames(groups=["A", "B"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = align(*build_inputs(f, w, s, group_col="group"))
    out = tm.signal_ic(p, 1, pooled=True, inference=True, n_resamples=100, seed=2)
    assert list(out.group) == ["A", "B", "(pooled)"]
    assert out.p_value.notna().all()
    assert out.loc[out.group == "(pooled)", "n"].iloc[0] == out.n.iloc[:2].sum()
