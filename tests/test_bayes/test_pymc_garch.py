"""Bayesian GARCH(1,1): garch_reg(engine="pymc") on seeded simulated GARCH data."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

import py_parsnip.engines.pymc_garch  # noqa: F401  (registers the engine)
from py_parsnip import garch_reg
from py_bayes.diagnostics import check_convergence

FAST = dict(draws=200, tune=200, chains=2, random_seed=5, progressbar=False)


def _garch(n=2000, omega=0.05, alpha=0.15, beta=0.8, mu=0.05, lam=0.0, seed=3, t_nu=None):
    rng = np.random.default_rng(seed)
    h = omega / (1 - alpha - beta)
    e = 0.0
    r = np.empty(n)
    for t in range(n):
        h = omega + alpha * e**2 + beta * h
        z = rng.standard_t(t_nu) * np.sqrt((t_nu - 2) / t_nu) if t_nu else rng.standard_normal()
        e = np.sqrt(h) * z
        r[t] = mu + lam * np.sqrt(h) + e
    return pd.DataFrame({"date": pd.date_range("2018-01-01", periods=n, freq="D"), "r": r})


@pytest.fixture(scope="module")
def garch_fit():
    df = _garch()
    return garch_reg(engine="pymc").set_args(**FAST).fit(df.iloc[:1980], "r ~ date"), df


def _ci90(fit, var):
    d = fit.fit_data["posterior_samples"].posterior[var].values.ravel()
    return np.percentile(d, 5), np.percentile(d, 95)


def test_recovers_garch_parameters(garch_fit):
    fit, _ = garch_fit
    coefs = fit.extract_outputs()[1].set_index("term")
    assert {"mu", "omega", "alpha[1]", "beta[1]", "persistence"} <= set(coefs.index)
    assert {"estimate", "std_error", "lower_ci", "upper_ci"} <= set(coefs.columns)
    lo, hi = _ci90(fit, "alpha")
    assert lo <= 0.15 <= hi
    lo, hi = _ci90(fit, "persistence")
    assert lo <= 0.95 <= hi


def test_agrees_with_maximum_likelihood(garch_fit):
    """Posterior means track the arch MLE on the same sample (flat-ish priors)."""
    arch = pytest.importorskip("arch")
    fit, df = garch_fit
    res = arch.arch_model(df["r"].iloc[:1980]).fit(disp="off")
    mle_pers = float(res.params["alpha[1]"] + res.params["beta[1]"])
    post = fit.fit_data["posterior_samples"].posterior["persistence"].values.ravel()
    assert abs(post.mean() - mle_pers) < 0.06


def test_variance_forecast_columns(garch_fit):
    fit, df = garch_fit
    pred = fit.predict(df.iloc[1980:], type="conf_int")
    assert len(pred) == 20
    for col in (".pred", ".pred_lower", ".pred_upper", ".pred_variance", ".pred_volatility"):
        assert col in pred.columns and np.isfinite(pred[col]).all()
    assert np.all(pred[".pred_variance"] > 0)
    # variance forecast heads towards omega / (1 - alpha - beta) = 1.0
    assert 0.3 < pred[".pred_variance"].iloc[-1] < 3.0
    np.testing.assert_allclose(pred[".pred_volatility"] ** 2, pred[".pred_variance"])


def test_outputs_and_convergence(garch_fit):
    fit, df = garch_fit
    outputs, _, stats = fit.extract_outputs()
    assert "conditional_variance" in outputs.columns
    assert {"persistence", "qlike", "max_rhat"} <= set(stats["metric"])
    diag = check_convergence(fit, warn=False)
    assert {"rhat_ok", "ess_ok", "divergences_ok"} <= set(diag)


def test_unsupported_configuration_raises():
    df = _garch(80)
    with pytest.raises(NotImplementedError, match="arch"):
        garch_reg(vol="egarch", engine="pymc").set_args(**FAST).fit(df, "r ~ date")
    with pytest.raises(ValueError, match="garch_in_mean"):
        garch_reg(engine="pymc").set_args(garch_in_mean="bogus", **FAST).fit(df, "r ~ date")


@pytest.mark.slow
def test_garch_in_mean_student_t():
    df = _garch(n=1500, lam=0.4, mu=0.0, t_nu=6, seed=8)
    spec = garch_reg(distribution="t", engine="pymc").set_args(garch_in_mean=True, **FAST)
    fit = spec.fit(df, "r ~ date")
    coefs = fit.extract_outputs()[1].set_index("term")
    assert {"lambda", "nu"} <= set(coefs.index)
    lo, hi = _ci90(fit, "lambda_z")
    assert lo <= 0.4 <= hi
    future = pd.DataFrame({"date": pd.date_range(df["date"].iloc[-1], periods=6, freq="D")[1:]})
    pred = fit.predict(future, type="conf_int")
    assert len(pred) == 5 and (pred[".pred_upper"] > pred[".pred_lower"]).all()
