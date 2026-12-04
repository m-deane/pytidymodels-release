"""rule_fit xrf-style engine: XGBoost rule generator, boosting args, penalty path."""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import rule_fit

warnings.filterwarnings("ignore")


def _reg(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)}
    )
    df["y"] = 3.0 * df["x1"] + 2.0 * (df["x2"] > 0.5) + 1.0
    return df


def _fit(df, **kw):
    return rule_fit(engine="xrf", **kw).set_mode("regression").fit(df, "y ~ x1 + x2 + x3")


def test_xrf_args_recorded_on_spec():
    s = rule_fit(
        trees=7,
        learn_rate=0.2,
        min_n=3,
        loss_reduction=0.1,
        sample_size=0.8,
        mtry=2,
        tree_depth=3,
        penalty=0.05,
        engine="xrf",
    )
    a = dict(s.args)
    assert a == {
        "trees": 7,
        "learn_rate": 0.2,
        "min_n": 3,
        "loss_reduction": 0.1,
        "sample_size": 0.8,
        "mtry": 2,
        "tree_depth": 3,
        "penalty": 0.05,
    }


def test_imodels_engine_rejects_xgboost_only_args():
    df = _reg()
    with pytest.raises(ValueError, match="xrf"):
        rule_fit(trees=5, engine="imodels").set_mode("regression").fit(df, "y ~ x1 + x2")


def test_xrf_rejects_imodels_only_args():
    df = _reg()
    with pytest.raises(ValueError, match="max_rules"):
        rule_fit(max_rules=5, engine="xrf").set_mode("regression").fit(df, "y ~ x1 + x2")


def test_xrf_recovers_noise_free_signal():
    df = _reg()
    fit = _fit(df, trees=20, tree_depth=2, penalty=1e-4)
    pred = fit.predict(df)[".pred"].to_numpy()
    ss_res = float(((df["y"].to_numpy() - pred) ** 2).sum())
    ss_tot = float(((df["y"] - df["y"].mean()) ** 2).sum())
    assert 1 - ss_res / ss_tot > 0.99
    _, coefs, _ = fit.extract_outputs()
    lin = coefs[(coefs["term_type"] == "linear") & (coefs["variable"] == "x1")]
    assert abs(float(lin["coefficient"].iloc[0]) - 3.0) < 0.3


def test_huge_penalty_predicts_training_mean():
    # lasso with lambda >= lambda_max zeroes every coefficient; the fit is the intercept = mean(y)
    df = _reg()
    fit = _fit(df, trees=5, tree_depth=2, penalty=1e6)
    pred = fit.predict(df)[".pred"].to_numpy()
    np.testing.assert_allclose(pred, df["y"].mean(), atol=1e-8)
    _, coefs, _ = fit.extract_outputs()
    assert (coefs["coefficient"] == 0).all()


def test_rule_support_matches_data():
    df = _reg()
    fit = _fit(df, trees=4, tree_depth=2, penalty=1e-3)
    _, coefs, _ = fit.extract_outputs()
    rules = coefs[coefs["term_type"] == "rule"]
    assert len(rules) > 0
    X = df[["x1", "x2", "x3"]].astype("float32").astype("float64")
    for r in rules.itertuples():
        assert abs(float(X.eval(r.variable).mean()) - r.support) < 1e-9


def test_rule_count_bounded_by_tree_geometry():
    # depth-2 tree has at most 2 + 4 = 6 non-root nodes; 3 trees -> <= 18 candidate rules
    df = _reg()
    fit = _fit(df, trees=3, tree_depth=2, penalty=1e-3)
    _, coefs, _ = fit.extract_outputs()
    assert 0 < (coefs["term_type"] == "rule").sum() <= 18


def test_penalty_path_is_monotone_and_ends_at_zero():
    from py_parsnip.models.rule_fit import rule_fit_penalty_path

    df = _reg()
    fit = _fit(df, trees=5, tree_depth=2, penalty=0.01)
    path = rule_fit_penalty_path(fit)
    assert {"penalty", "n_nonzero"} <= set(path.columns)
    assert path["penalty"].is_monotonic_decreasing
    assert path["n_nonzero"].iloc[0] == 0  # lambda_max zeroes everything
    assert path["n_nonzero"].iloc[-1] > 0
    assert (np.diff(path["n_nonzero"].to_numpy()) >= -2).all()  # near-monotone (lasso path)


def test_multi_predict_matches_direct_refit():
    from py_parsnip.models.rule_fit import rule_fit_multi_predict

    df = _reg()
    base = dict(trees=5, tree_depth=2, learn_rate=0.3)
    fit = _fit(df, penalty=0.02, **base)
    pens = [0.5, 0.1, 0.02]
    mp = rule_fit_multi_predict(fit, df, penalty=pens)
    assert list(mp.columns[:2]) == ["penalty", ".row"]
    assert len(mp) == len(df) * len(pens)
    for p in pens:
        direct = _fit(df, penalty=p, **base).predict(df)[".pred"].to_numpy()
        got = mp.loc[mp["penalty"] == p, ".pred"].to_numpy()
        np.testing.assert_allclose(got, direct, atol=2e-3)


def test_classification_binary_string_outcome():
    rng = np.random.default_rng(2)
    n = 400
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["cls"] = np.where(df["x1"] + 0.2 * rng.normal(size=n) > 0, "up", "down")
    fit = (
        rule_fit(trees=10, tree_depth=2, penalty=0.01, engine="xrf")
        .set_mode("classification")
        .fit(df, "cls ~ x1 + x2")
    )
    cls = fit.predict(df, type="class")[".pred_class"]
    assert (cls.to_numpy() == df["cls"].to_numpy()).mean() > 0.9
    prob = fit.predict(df, type="prob")
    np.testing.assert_allclose(prob.sum(axis=1).to_numpy(), 1.0, atol=1e-9)


def test_default_penalty_selected_by_cv_when_unset():
    df = _reg()
    fit = _fit(df, trees=5, tree_depth=2)
    _, coefs, stats = fit.extract_outputs()
    assert (coefs["coefficient"] != 0).any()
    assert "penalty" in set(stats["metric"])


def test_lasso_solution_satisfies_kkt_conditions():
    # Optimality of min (1/2n)||y - b0 - Zb||^2 + lam*||b||_1 (glmnet scaling):
    #   active j:   Z_j' r / n = lam * sign(b_j);   inactive j: |Z_j' r / n| <= lam
    df = _reg()
    lam = 0.05
    m = _fit(df, trees=6, tree_depth=2, penalty=lam).fit_data["model"]
    Z, b = m._Z, m.coef_std_
    r = m._y - (m.intercept_std_ + Z @ b)
    g = Z.T @ r / len(r)
    active = b != 0
    assert active.any() and (~active).any()
    np.testing.assert_allclose(g[active], lam * np.sign(b[active]), atol=1e-6)
    assert (np.abs(g[~active]) <= lam + 1e-6).all()
    assert abs(r.mean()) < 1e-8  # unpenalised intercept
