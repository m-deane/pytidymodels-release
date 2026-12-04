"""R-parity diagnostics: White / Goldfeld-Quandt tests and GLM influence."""

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.stats.diagnostic as smd

from py_parsnip import glm, linear_reg, logistic_reg, poisson_reg, influence_outliers
from py_parsnip import heteroscedasticity_tests
from py_parsnip.utils.influence import INFLUENCE_COLUMNS


@pytest.fixture
def het_data():
    rng = np.random.default_rng(3)
    n = 150
    x1 = rng.uniform(1, 10, n)
    x2 = rng.normal(size=n)
    y = 1 + 2 * x1 - x2 + rng.normal(size=n) * x1  # variance grows with x1
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y}).sort_values("x1").reset_index(drop=True)


def _ols(df):
    X = sm.add_constant(df[["x1", "x2"]])
    return sm.OLS(df["y"], X).fit(), X


def test_tidy_frame_matches_statsmodels(het_data):
    res, X = _ols(het_data)
    out = heteroscedasticity_tests(res.resid, X, endog=res.model.endog)
    assert list(out.columns) == ["test", "statistic", "p_value"]
    assert list(out["test"]) == ["breusch_pagan", "white", "goldfeld_quandt"]
    bp = smd.het_breuschpagan(res.resid, X)
    wh = smd.het_white(res.resid, X)
    gq = smd.het_goldfeldquandt(res.model.endog, X)
    row = out.set_index("test")
    assert row.loc["breusch_pagan", "statistic"] == pytest.approx(bp[0])
    assert row.loc["breusch_pagan", "p_value"] == pytest.approx(bp[1])
    assert row.loc["white", "statistic"] == pytest.approx(wh[0])
    assert row.loc["white", "p_value"] == pytest.approx(wh[1])
    assert row.loc["goldfeld_quandt", "statistic"] == pytest.approx(gq[0])
    assert row.loc["goldfeld_quandt", "p_value"] == pytest.approx(gq[1])
    # Variance grows with x1 so all three should reject
    assert (out["p_value"] < 0.05).all()


def test_goldfeld_quandt_nan_without_endog(het_data):
    res, X = _ols(het_data)
    out = heteroscedasticity_tests(res.resid, X).set_index("test")
    assert np.isnan(out.loc["goldfeld_quandt", "p_value"])
    assert np.isfinite(out.loc["white", "p_value"])


def test_subset_and_unknown_test(het_data):
    res, X = _ols(het_data)
    out = heteroscedasticity_tests(res.resid, X, tests=["white"])
    assert list(out["test"]) == ["white"]
    with pytest.raises(ValueError, match="Unknown"):
        heteroscedasticity_tests(res.resid, X, tests=["nope"])


@pytest.mark.parametrize("engine", ["statsmodels", "sklearn"])
def test_linear_reg_stats_include_white_and_gq(het_data, engine):
    fit = linear_reg().set_engine(engine).fit(het_data, "y ~ x1 + x2")
    stats = fit.extract_outputs()[2]
    res, X = _ols(het_data)
    wh = smd.het_white(res.resid, X)
    gq = smd.het_goldfeldquandt(res.model.endog, X)
    m = stats.drop_duplicates("metric").set_index("metric")["value"]
    assert m["white_stat"] == pytest.approx(wh[0], rel=1e-6)
    assert m["white_p"] == pytest.approx(wh[1], rel=1e-6)
    assert m["goldfeld_quandt_stat"] == pytest.approx(gq[0], rel=1e-6)
    assert m["goldfeld_quandt_p"] == pytest.approx(gq[1], rel=1e-6)


@pytest.fixture
def count_data():
    rng = np.random.default_rng(7)
    n = 150
    df = pd.DataFrame({"x": rng.normal(size=n)})
    df["y"] = rng.poisson(np.exp(0.3 + 0.6 * df["x"]))
    return df


def test_poisson_reg_influence_matches_glm(count_data):
    fit = poisson_reg().fit(count_data, "y ~ x")
    out = fit.extract_outputs()[0]
    ref = glm(family="poisson").fit(count_data, "y ~ x").extract_outputs()[0]
    for col in INFLUENCE_COLUMNS:
        np.testing.assert_allclose(out[col], ref[col], atol=1e-8)
    assert len(influence_outliers(fit, cooks_threshold=0.0)) > 0


def test_glm_binomial_influence_matches_statsmodels():
    rng = np.random.default_rng(11)
    n = 200
    df = pd.DataFrame({"x": rng.normal(size=n)})
    df["y"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-(0.2 + 0.9 * df["x"])))).astype(int)
    fit = glm(family="binomial").fit(df, "y ~ x")
    tr = fit.extract_outputs()[0]
    res = sm.GLM(df["y"], sm.add_constant(df[["x"]]), family=sm.families.Binomial()).fit()
    infl = res.get_influence()
    np.testing.assert_allclose(tr["leverage"], infl.hat_matrix_diag, atol=1e-8)
    np.testing.assert_allclose(tr["cooks_d"], infl.cooks_distance[0], atol=1e-8)
    assert np.isfinite(tr["student_resid"]).all()


def test_unsupported_engine_error_is_clear(count_data):
    df = count_data.assign(y=(count_data["y"] > 1).astype(int))
    fit = logistic_reg().fit(df, "y ~ x")
    with pytest.raises(ValueError, match=r"logistic_reg.*sklearn.*glm\(family=\"binomial\"\)"):
        influence_outliers(fit)


def test_goldfeld_quandt_drop_zero_and_fraction(het_data):
    res, X = _ols(het_data)
    base = heteroscedasticity_tests(res.resid, X, endog=res.model.endog, tests=["goldfeld_quandt"])
    zero = heteroscedasticity_tests(
        res.resid, X, endog=res.model.endog, tests=["goldfeld_quandt"], drop=0.0
    )
    assert zero["statistic"].iloc[0] == pytest.approx(base["statistic"].iloc[0])
    frac = heteroscedasticity_tests(
        res.resid, X, endog=res.model.endog, tests=["goldfeld_quandt"], drop=0.2
    )
    gq = smd.het_goldfeldquandt(res.model.endog, X, drop=0.2)
    assert frac["statistic"].iloc[0] == pytest.approx(gq[0])


def test_white_skips_designs_over_the_cell_budget(monkeypatch):
    # White's auxiliary regression has k(k+1)/2 columns, so a wide design must not be
    # built: an over-budget White result is NaN, and the heavy statsmodels call is skipped.
    import py_parsnip.utils.heteroscedasticity as het

    calls = []
    monkeypatch.setattr(smd, "het_white", lambda *a, **k: calls.append(1) or (0.0, 1.0))
    rng = np.random.default_rng(0)
    X = sm.add_constant(rng.normal(size=(200, 40)))  # 41 columns -> 861 aux columns
    resid = rng.normal(size=200)

    with pytest.warns(UserWarning, match="White"):
        frame = het.heteroscedasticity_tests(resid, X, tests=["white"], white_max_cells=10_000)
    assert np.isnan(frame["statistic"].iloc[0]) and not calls

    stats = het.heteroscedasticity_stats(resid, X, None, white_max_cells=10_000)
    assert np.isnan(stats["white_stat"]) and not calls

    het.heteroscedasticity_tests(resid, X, tests=["white"], white_max_cells=None)
    assert calls == [1]  # None lifts the budget


def test_goldfeld_quandt_keeps_a_no_intercept_design_as_fitted(het_data):
    # GQ refits the regression on each end of the sample, so it must refit the model that
    # was actually fitted. A no-intercept design must not gain a constant (BP and White
    # still need one for their auxiliary regressions).
    X = het_data[["x1", "x2"]].to_numpy()
    y = het_data["y"].to_numpy()
    res = sm.OLS(y, X).fit()
    frame = heteroscedasticity_tests(res.resid, X, endog=y, tests=["goldfeld_quandt"])
    expected = smd.het_goldfeldquandt(y, X, alternative="increasing")[:2]
    assert frame["statistic"].iloc[0] == pytest.approx(expected[0])
    assert frame["p_value"].iloc[0] == pytest.approx(expected[1])


def test_sklearn_engine_gq_follows_fit_intercept(het_data):
    from py_parsnip.engines.sklearn_linear_reg import SklearnLinearEngine  # noqa: F401
    import py_parsnip.utils.heteroscedasticity as het

    seen = []
    real = het.heteroscedasticity_stats

    def spy(resid, exog, endog=None, **kw):
        seen.append(np.asarray(exog).shape[1])
        return real(resid, exog, endog, **kw)

    import pytest as _pt

    mp = _pt.MonkeyPatch()
    mp.setattr(het, "heteroscedasticity_stats", spy)
    try:
        fit = linear_reg(intercept=False).set_engine("sklearn").fit(het_data, "y ~ x1 + x2")
        fit.extract_outputs()
    finally:
        mp.undo()
    assert seen and seen[-1] == 2  # no column of ones added for a no-intercept fit
