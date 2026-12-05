"""Review fix #9: StepVip must weight PLS components by the outcome variance
they explain (SS_a = q_a^2 * t_a't_a), not by the X variance alone.

Old code: SS_a = t_a't_a. On the DGP below it scored pure-noise column n0 at
1.31 (kept) and the true signal s3 at 0.70 (dropped).
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.cross_decomposition import PLSRegression

from py_recipes.steps.feature_selection_advanced import StepVip


def _nipals_pls1_vip(X, y, n_comp):
    """Independent textbook PLS1 (NIPALS) VIP on standardised data."""
    X = (X - X.mean(0)) / X.std(0, ddof=1)
    y = (y - y.mean()) / y.std(ddof=1)
    p = X.shape[1]
    W, SS = [], []
    Xa, ya = X.copy(), y.copy()
    for _ in range(n_comp):
        w = Xa.T @ ya
        w = w / np.linalg.norm(w)
        t = Xa @ w
        tt = t @ t
        load = Xa.T @ t / tt
        q = ya @ t / tt
        Xa = Xa - np.outer(t, load)
        ya = ya - q * t
        W.append(w)
        SS.append(q**2 * tt)
    W = np.array(W).T
    SS = np.array(SS)
    return np.sqrt(p * (W**2 @ SS) / SS.sum())


@pytest.fixture
def data():
    rng = np.random.default_rng(1)
    n = 300
    X = rng.standard_normal((n, 8))
    y = 2 * X[:, 0] + 1.5 * X[:, 1] - 1.5 * X[:, 2] + 0.5 * rng.standard_normal(n)
    d = pd.DataFrame(X, columns=["s1", "s2", "s3"] + [f"n{i}" for i in range(5)])
    d["y"] = y
    return d


@pytest.mark.parametrize("num_comp", [1, 2, 3])
def test_vip_matches_hand_nipals(data, num_comp):
    prepped = StepVip(outcome="y", num_comp=num_comp).prep(data)
    X = data.drop(columns="y").to_numpy()
    expected = _nipals_pls1_vip(X, data["y"].to_numpy(), num_comp)
    got = np.array([prepped.vip_scores[c] for c in data.columns if c != "y"])
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=1e-8)


def test_one_component_closed_form(data):
    """With one component VIP_j = sqrt(p) * |w_j|, w = X'y / ||X'y|| (standardised)."""
    X = data.drop(columns="y").to_numpy()
    Xs = (X - X.mean(0)) / X.std(0, ddof=1)
    w = Xs.T @ data["y"].to_numpy()
    w = w / np.linalg.norm(w)
    prepped = StepVip(outcome="y", num_comp=1).prep(data)
    got = np.array([prepped.vip_scores[c] for c in data.columns if c != "y"])
    np.testing.assert_allclose(got, np.sqrt(8) * np.abs(w), rtol=1e-8)


def test_vip_sum_of_squares_equals_p(data):
    prepped = StepVip(outcome="y", num_comp=3).prep(data)
    assert np.isclose(sum(v**2 for v in prepped.vip_scores.values()), 8.0)


def test_noise_dropped_signals_kept(data):
    prepped = StepVip(outcome="y", num_comp=3).prep(data)
    assert sorted(prepped.selected_features) == ["s1", "s2", "s3"]
    baked = prepped.bake(data)
    assert sorted(baked.columns) == ["s1", "s2", "s3", "y"]
    for c in ["n0", "n1", "n2", "n3", "n4"]:
        assert prepped.vip_scores[c] < 1.0


def test_vip_uses_y_loadings_not_x_variance(data):
    """Recompute both formulas from the fitted sklearn model: only the y-weighted
    one is what the step returns."""
    X = data.drop(columns="y")
    pls = PLSRegression(n_components=3).fit(X, data["y"])
    W, T, Q = pls.x_weights_, pls.x_scores_, pls.y_loadings_
    ss_y = (Q[0] ** 2) * (T**2).sum(0)
    ss_x = (T**2).sum(0)
    vip_y = np.sqrt(8 * (W**2 @ ss_y) / ss_y.sum())
    vip_x = np.sqrt(8 * (W**2 @ ss_x) / ss_x.sum())
    got = np.array(list(StepVip(outcome="y", num_comp=3).prep(data).vip_scores.values()))
    np.testing.assert_allclose(got, vip_y, rtol=1e-8)
    assert not np.allclose(got, vip_x, rtol=1e-3)


def test_single_predictor_is_kept(data):
    d = data[["s1", "y"]]
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        prepped = StepVip(outcome="y").prep(d)
    assert prepped.selected_features == ["s1"]
    assert np.isclose(prepped.vip_scores["s1"], 1.0)
    assert any("one numeric predictor" in str(x.message) for x in w)
