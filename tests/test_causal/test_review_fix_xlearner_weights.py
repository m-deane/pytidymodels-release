"""
Review fix #5: X-learner propensity weighting.

Kunzel et al. (2019, PNAS) combine the two CATE models as
``g(x)*tau_0(x) + (1-g(x))*tau_1(x)`` with g = e(x). The library used the
reverse, ``e*tau_1 + (1-e)*tau_0``. tau_0 is fitted on the control units'
imputed effects ``mu_1(X_0) - Y_0``, which rely on the treated-arm model
mu_1, so tau_0 is the better estimate where treated units are plentiful
(high e) and should get weight e.

The DGP below has unbalanced treatment (about 10% treated, propensity rising
in ``b``), a heterogeneous effect and a known true CATE. Base model: a random
forest with a minimum leaf size (the small arm's CATE model is regularised,
which is the setting the paper's argument assumes).
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor

from py_causal import XLearner

COVS = ["a", "b", "c"]


def _dgp(rng, n):
    X = rng.uniform(-1, 1, (n, 3))
    e = 1 / (1 + np.exp(-(-2.5 + 1.5 * X[:, 1])))
    f = 2 * np.sin(2 * X[:, 0]) + X[:, 1] ** 2
    tau = 1 + 0.5 * X[:, 0]
    t = rng.binomial(1, e)
    y = f + t * tau + rng.normal(0, 0.5, n)
    df = pd.DataFrame(X, columns=COVS)
    df["t"] = t
    df["y"] = y
    return df, tau


def _fit(seed):
    rng = np.random.default_rng(100 + seed)
    train, _ = _dgp(rng, 2000)
    test, true_cate = _dgp(rng, 2000)
    base = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=seed, n_jobs=1)
    learner = XLearner(base_model=base).fit(train, "y", "t", COVS)
    return learner, test, true_cate


def test_predict_is_paper_combination():
    learner, test, _ = _fit(0)
    X = test[COVS].values
    e = learner._propensity.predict_proba(X)[:, 1]
    tau_0 = learner._tau_0.predict(X)
    tau_1 = learner._tau_1.predict(X)
    np.testing.assert_allclose(learner.predict(test), e * tau_0 + (1 - e) * tau_1)


def test_paper_weighting_has_lower_cate_rmse():
    rmse_pred, rmse_reversed = [], []
    for seed in range(3):
        learner, test, true_cate = _fit(seed)
        X = test[COVS].values
        e = learner._propensity.predict_proba(X)[:, 1]
        reversed_form = e * learner._tau_1.predict(X) + (1 - e) * learner._tau_0.predict(X)
        rmse_pred.append(np.sqrt(np.mean((learner.predict(test) - true_cate) ** 2)))
        rmse_reversed.append(np.sqrt(np.mean((reversed_form - true_cate) ** 2)))
    # Observed over 10 seeds: 0.175 (paper) vs 0.298 (reversed).
    assert np.mean(rmse_pred) < 0.8 * np.mean(rmse_reversed), (rmse_pred, rmse_reversed)
    assert all(p < r for p, r in zip(rmse_pred, rmse_reversed))
