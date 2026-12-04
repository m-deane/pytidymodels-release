"""Unified filter-score registry (py_recipes.filter_scores).

Every score is checked against a hand or reference computation on small
seeded data.
"""

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score

from py_recipes.filter_scores import (
    FILTER_SCORES,
    compute_filter_scores,
    get_filter_score,
    list_filter_scores,
    score_filter,
)
from py_recipes.steps.filter_supervised import StepFilterMutualInfo, StepFilterRfImportance


@pytest.fixture
def reg_data():
    rng = np.random.default_rng(42)
    n = 120
    df = pd.DataFrame(
        {
            "x1": rng.normal(size=n),
            "x2": rng.normal(size=n),
            "x3": rng.exponential(size=n),
            "grp": rng.choice(["a", "b", "c"], size=n),
        }
    )
    df["y"] = 2.0 * df["x1"] - 0.5 * df["x3"] ** 2 + rng.normal(scale=0.5, size=n)
    return df


@pytest.fixture
def cls_data():
    rng = np.random.default_rng(7)
    n = 150
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["cls"] = np.where(df["x1"] + rng.normal(scale=0.7, size=n) > 0, "yes", "no")
    df["lvl"] = np.where(df["cls"] == "yes", rng.choice(["u", "v"], n, p=[0.8, 0.2]), "v")
    return df


def test_registry_lists_all_scores_with_directions():
    table = list_filter_scores()
    assert list(table.columns) == ["name", "direction", "description"]
    expected = {
        "cor_pearson",
        "cor_spearman",
        "aov_fstat",
        "aov_pval",
        "roc_auc",
        "mutual_info",
        "info_gain",
        "gain_ratio",
        "symmetrical_uncertainty",
        "chisq_pval",
        "fisher_pval",
        "imp_rf",
        "imp_rf_permutation",
        "imp_rf_conditional",
        "variance",
    }
    assert set(table["name"]) == expected
    minimize = set(table.loc[table["direction"] == "minimize", "name"])
    assert minimize == {"aov_pval", "chisq_pval", "fisher_pval"}


@pytest.mark.parametrize("name", sorted(FILTER_SCORES))
def test_every_score_shares_the_tidy_contract(reg_data, name):
    out = score_filter(name, reg_data, "y")
    assert list(out.columns) == ["variable", "score", "direction"]
    assert list(out["variable"]) == ["x1", "x2", "x3", "grp"]  # outcome never scored
    assert set(out["direction"]) == {get_filter_score(name).direction}


def test_unknown_score_name_raises():
    with pytest.raises(ValueError, match="unknown filter score"):
        get_filter_score("not_a_score")


def test_outcome_in_explicit_columns_is_dropped(reg_data):
    out = score_filter("cor_pearson", reg_data, "y", columns=["x1", "y"])
    assert list(out["variable"]) == ["x1"]


def test_cor_pearson_matches_numpy(reg_data):
    out = score_filter("cor_pearson", reg_data, "y").set_index("variable")["score"]
    for col in ["x1", "x2", "x3"]:
        ref = abs(np.corrcoef(reg_data[col], reg_data["y"])[0, 1])
        assert out[col] == pytest.approx(ref, rel=1e-12)
    assert np.isnan(out["grp"])


def test_cor_spearman_matches_scipy(reg_data):
    out = score_filter("cor_spearman", reg_data, "y").set_index("variable")["score"]
    for col in ["x1", "x2", "x3"]:
        ref = abs(stats.spearmanr(reg_data[col], reg_data["y"]).statistic)
        assert out[col] == pytest.approx(ref, rel=1e-12)


def test_cor_spearman_drops_missing_pairwise(reg_data):
    df = reg_data.copy()
    df.loc[:9, "x1"] = np.nan
    out = score_filter("cor_spearman", df, "y", columns=["x1"])["score"].iloc[0]
    ok = df["x1"].notna()
    ref = abs(stats.spearmanr(df.loc[ok, "x1"], df.loc[ok, "y"]).statistic)
    assert out == pytest.approx(ref, rel=1e-12)


def test_aov_scores_match_f_regression(reg_data):
    cols = ["x1", "x2", "x3"]
    f_ref, p_ref = f_regression(reg_data[cols].to_numpy(), reg_data["y"].to_numpy())
    fstat = score_filter("aov_fstat", reg_data, "y", columns=cols)["score"].to_numpy()
    pval = score_filter("aov_pval", reg_data, "y", columns=cols)["score"].to_numpy()
    np.testing.assert_allclose(fstat, f_ref, rtol=1e-10)
    np.testing.assert_allclose(pval, p_ref, rtol=1e-8)


def test_roc_auc_matches_sklearn(cls_data):
    out = score_filter("roc_auc", cls_data, "cls", columns=["x1", "x2"])
    out = out.set_index("variable")["score"]
    for col in ["x1", "x2"]:
        auc = roc_auc_score(cls_data["cls"], cls_data[col])
        assert out[col] == pytest.approx(max(auc, 1 - auc), rel=1e-12)


def test_mutual_info_reuses_wave1_step(reg_data):
    cols = ["x1", "x2", "x3"]
    step = StepFilterMutualInfo(outcome="y", top_p=1.0, columns=cols, random_state=0)
    ref = step.prep(reg_data).scores_.set_index("variable")["score"]
    out = score_filter("mutual_info", reg_data, "y", columns=cols).set_index("variable")["score"]
    for col in cols:
        assert out[col] == pytest.approx(ref[col], rel=1e-12)


def test_imp_rf_reuses_wave1_step(reg_data):
    cols = ["x1", "x2", "x3"]
    step = StepFilterRfImportance(outcome="y", top_p=1.0, columns=cols, random_state=0)
    ref = step.prep(reg_data).scores_.set_index("variable")["score"]
    out = score_filter("imp_rf", reg_data, "y", columns=cols).set_index("variable")["score"]
    for col in cols:
        assert out[col] == pytest.approx(ref[col], rel=1e-12)


def _entropy(p):
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def test_info_theoretic_scores_match_hand_computation():
    # x splits y: x='a' -> y all 'p'; x='b' -> half 'p', half 'q'.
    df = pd.DataFrame(
        {"x": ["a", "a", "b", "b"], "y": ["p", "p", "p", "q"]},
    )
    h_y = _entropy([0.75, 0.25])
    h_y_given_x = 0.5 * 0.0 + 0.5 * 1.0
    gain = h_y - h_y_given_x
    h_x = 1.0
    ig = score_filter("info_gain", df, "y")["score"].iloc[0]
    gr = score_filter("gain_ratio", df, "y")["score"].iloc[0]
    su = score_filter("symmetrical_uncertainty", df, "y")["score"].iloc[0]
    assert ig == pytest.approx(gain, abs=1e-12)
    assert gr == pytest.approx(gain / h_x, abs=1e-12)
    assert su == pytest.approx(2 * gain / (h_x + h_y), abs=1e-12)


def test_info_theoretic_discretizes_numeric_predictor():
    # 8 distinct x values, 2 equal-frequency bins -> lower half / upper half,
    # which separate a binary numeric y perfectly: gain = H(Y) = 1 bit.
    df = pd.DataFrame({"x": np.arange(8.0), "y": [0.0] * 4 + [1.0] * 4})
    ig = score_filter("info_gain", df, "y", n_bins=2)["score"].iloc[0]
    gr = score_filter("gain_ratio", df, "y", n_bins=2)["score"].iloc[0]
    su = score_filter("symmetrical_uncertainty", df, "y", n_bins=2)["score"].iloc[0]
    assert ig == pytest.approx(1.0)
    assert gr == pytest.approx(1.0)
    assert su == pytest.approx(1.0)


def test_info_theoretic_independent_predictor_scores_zero():
    df = pd.DataFrame({"x": ["a", "b"] * 4, "y": ["p", "p", "q", "q"] * 2})
    for name in ("info_gain", "gain_ratio", "symmetrical_uncertainty"):
        assert score_filter(name, df, "y")["score"].iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_info_theoretic_rejects_too_few_bins(reg_data):
    with pytest.raises(ValueError, match="n_bins"):
        score_filter("info_gain", reg_data, "y", n_bins=1)


def test_chisq_and_fisher_pvalues_match_scipy(cls_data):
    table = pd.crosstab(cls_data["lvl"], cls_data["cls"])
    chi_ref = stats.chi2_contingency(table)[1]
    fisher_ref = stats.fisher_exact(table)[1]
    chi = score_filter("chisq_pval", cls_data, "cls", columns=["lvl"])["score"].iloc[0]
    fis = score_filter("fisher_pval", cls_data, "cls", columns=["lvl"])["score"].iloc[0]
    assert chi == pytest.approx(chi_ref, rel=1e-8)
    assert fis == pytest.approx(fisher_ref, rel=1e-8)


def test_imp_rf_permutation_matches_manual_holdout(reg_data):
    cols = ["x1", "x2", "x3"]
    out = score_filter(
        "imp_rf_permutation", reg_data, "y", columns=cols, trees=50, n_repeats=4, holdout=0.25
    ).set_index("variable")["score"]
    n = len(reg_data)
    n_test = int(round(n * 0.25))
    X = reg_data[cols].to_numpy(dtype=float)
    y = reg_data["y"]
    model = RandomForestRegressor(n_estimators=50, random_state=0)
    model.fit(X[: n - n_test], y.iloc[: n - n_test])
    ref = permutation_importance(
        model, X[n - n_test :], y.iloc[n - n_test :], n_repeats=4, random_state=0
    ).importances_mean
    np.testing.assert_allclose(out[cols].to_numpy(), ref, rtol=1e-12)
    # The informative predictor ranks first; noise is near zero.
    assert out["x1"] > out["x2"]


def test_compute_filter_scores_wide_table(reg_data):
    table = compute_filter_scores(
        reg_data,
        "y",
        ["cor_pearson", "imp_rf"],
        columns=["x1", "x2"],
        options={"imp_rf": {"trees": 30}},
    )
    assert list(table.columns) == ["cor_pearson", "imp_rf"]
    assert list(table.index) == ["x1", "x2"]
    assert table.index.name == "variable"
    with pytest.raises(ValueError, match="not requested"):
        compute_filter_scores(reg_data, "y", ["cor_pearson"], options={"imp_rf": {}})


# ---------------------------------------------------------------------------
# imp_rf_conditional: conditional permutation importance (Strobl et al. 2008)
# ---------------------------------------------------------------------------


def _proxy_frame(seed, n=800):
    """y is driven by x1 only; x2 is a noisy copy of x1; x3 is pure noise."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(size=n)
    return pd.DataFrame(
        {
            "x1": x1,
            "x2": x1 + rng.normal(scale=0.1, size=n),
            "x3": rng.normal(size=n),
            "y": 2 * x1 + rng.normal(scale=2.0, size=n),
        }
    )


def test_imp_rf_conditional_lowers_importance_of_a_pure_proxy():
    """Known answer: x2 only proxies x1, so conditioning on x1 removes its credit.

    Over 8 simulated frames the mean marginal importance of x2 is ~0.14 and the
    conditional one ~0.03 (measured when the test was written); it must be
    lower on every seed and by at least half on average.
    """
    marginal, conditional = [], []
    for seed in range(8):
        df = _proxy_frame(seed)
        kw = dict(trees=100, n_repeats=10, random_state=seed)
        marginal.append(
            score_filter("imp_rf_permutation", df, "y", **kw).set_index("variable")["score"]
        )
        conditional.append(
            score_filter("imp_rf_conditional", df, "y", **kw).set_index("variable")["score"]
        )
    marginal, conditional = pd.DataFrame(marginal), pd.DataFrame(conditional)
    assert (conditional["x2"] < marginal["x2"]).all()
    assert conditional["x2"].mean() < 0.5 * marginal["x2"].mean()
    assert marginal["x2"].mean() > 0.05  # the proxy really is over-credited marginally
    # noise stays near zero and the driver/proxy pair still outranks it
    assert conditional["x3"].abs().mean() < 0.05
    assert conditional["x1"].mean() > conditional["x3"].mean()


def test_imp_rf_conditional_is_deterministic_and_follows_contract(reg_data):
    a = score_filter("imp_rf_conditional", reg_data, "y", trees=40, random_state=3)
    b = score_filter("imp_rf_conditional", reg_data, "y", trees=40, random_state=3)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == ["variable", "score", "direction"]
    assert set(a["direction"]) == {"maximize"}
    assert (
        a.set_index("variable").loc["grp", "score"] != a.set_index("variable").loc["grp", "score"]
    )


def test_imp_rf_conditional_uncorrelated_predictors_match_marginal_scale():
    """With no correlated covariates every stratum is the whole sample (marginal)."""
    rng = np.random.default_rng(5)
    n = 600
    df = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    df["y"] = 3 * df["a"] + rng.normal(scale=0.3, size=n)
    kw = dict(trees=80, n_repeats=10, random_state=1)
    cond = score_filter("imp_rf_conditional", df, "y", **kw).set_index("variable")["score"]
    marg = score_filter("imp_rf_permutation", df, "y", **kw).set_index("variable")["score"]
    assert cond["a"] > 0.5 and cond["b"] < 0.05
    assert abs(cond["a"] - marg["a"]) < 0.25 * marg["a"]


def test_imp_rf_conditional_class_outcome_and_weights():
    rng = np.random.default_rng(2)
    n = 400
    x1 = rng.normal(size=n)
    df = pd.DataFrame(
        {"x1": x1, "x2": x1 + rng.normal(scale=0.1, size=n), "x3": rng.normal(size=n)}
    )
    df["cls"] = np.where(x1 + rng.normal(scale=0.5, size=n) > 0, "yes", "no")
    df["w"] = rng.uniform(0.5, 2.0, size=n)
    out = score_filter("imp_rf_conditional", df, "cls", trees=40)
    assert out["score"].notna().all()
    weighted = score_filter("imp_rf_conditional", df, "cls", trees=40, case_weights="w")
    assert list(weighted["variable"]) == ["x1", "x2", "x3"]  # weight column never scored
    assert weighted["score"].notna().all()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"threshold": 1.5},
        {"threshold": -0.1},
        {"n_bins": 1},
        {"max_covariates": 0},
        {"holdout": 1.0},
    ],
)
def test_imp_rf_conditional_rejects_bad_options(reg_data, kwargs):
    with pytest.raises(ValueError):
        score_filter("imp_rf_conditional", reg_data, "y", trees=10, **kwargs)


def test_imp_rf_conditional_does_not_build_a_full_correlation_matrix(monkeypatch):
    # A wide upload must not allocate a predictor-by-predictor matrix (O(p**2) memory).
    import numpy as np
    import pandas as pd

    from py_recipes.filter_scores import score_imp_rf_conditional

    def _refuse(*args, **kwargs):
        raise AssertionError("np.corrcoef builds a p x p matrix")

    monkeypatch.setattr(np, "corrcoef", _refuse)
    rng = np.random.default_rng(5)
    n, p = 120, 40
    frame = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"x{i}" for i in range(p)])
    frame["y"] = frame["x0"] + rng.normal(scale=0.5, size=n)
    out = score_imp_rf_conditional(frame, "y", trees=20, n_repeats=1, random_state=0)
    assert len(out) == p
    assert out.set_index("variable").loc["x0", "score"] > 0
