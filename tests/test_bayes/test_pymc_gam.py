"""Bayesian P-spline GAM: gen_additive_mod(engine="pymc") on seeded nonlinear data."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

import py_parsnip.engines.pymc_gam  # noqa: F401  (registers the engine)
from py_parsnip import gen_additive_mod
from py_bayes.diagnostics import check_convergence

FAST = dict(draws=200, tune=200, chains=2, random_seed=9, progressbar=False)


def _data(n=200, seed=5):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-3, 3, n)
    x2 = rng.normal(size=n)
    y = 2 * np.sin(x1) + 0.5 * x2 + rng.normal(scale=0.3, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


@pytest.fixture(scope="module")
def gam_fit():
    df = _data()
    return gen_additive_mod(engine="pymc").set_args(**FAST).fit(df.iloc[:180], "y ~ x1 + x2"), df


def test_recovers_noise_scale(gam_fit):
    fit, _ = gam_fit
    sig = fit.fit_data["sigma_draws"]
    assert np.percentile(sig, 5) <= 0.3 <= np.percentile(sig, 95)
    coefs = fit.extract_outputs()[1].set_index("term")
    assert {"Intercept", "s(x1)", "s(x2)", "tau_s(x1)", "sigma"} <= set(coefs.index)
    assert {"estimate", "std_error", "lower_ci", "upper_ci"} <= set(coefs.columns)


def test_smooth_captures_nonlinearity(gam_fit):
    fit, df = gam_fit
    test = df.iloc[180:]
    pred = fit.predict(test)
    truth = 2 * np.sin(test["x1"]) + 0.5 * test["x2"]
    assert np.sqrt(np.mean((pred[".pred"] - truth) ** 2)) < 0.35


def test_interval_types(gam_fit):
    fit, df = gam_fit
    ci = fit.predict(df.iloc[180:], type="conf_int")
    pi = fit.predict(df.iloc[180:], type="pred_int")
    assert len(ci) == len(pi) == 20
    assert ((pi[".pred_upper"] - pi[".pred_lower"]) > (ci[".pred_upper"] - ci[".pred_lower"])).all()
    actual = df["y"].iloc[180:].to_numpy()
    assert ((actual >= pi[".pred_lower"]) & (actual <= pi[".pred_upper"])).mean() >= 0.8
    outputs, _, stats = fit.extract_outputs()
    assert {"rmse", "max_rhat"} <= set(stats["metric"])
    diag = check_convergence(fit, warn=False)
    assert {"rhat_ok", "ess_ok", "divergences_ok"} <= set(diag)


def test_binary_predictor_enters_linearly():
    rng = np.random.default_rng(1)
    n = 120
    x = rng.uniform(0, 1, n)
    g = rng.integers(0, 2, n).astype(float)
    y = np.exp(x) + 1.5 * g + rng.normal(scale=0.2, size=n)
    df = pd.DataFrame({"x": x, "g": g, "y": y})
    fit = gen_additive_mod(adjust_deg_free=6, engine="pymc").set_args(**FAST).fit(df, "y ~ x + g")
    coefs = fit.extract_outputs()[1].set_index("term")
    assert "s(g)" not in coefs.index and "s(x)" in coefs.index
    assert coefs.loc["g", "lower_ci"] < 1.5 < coefs.loc["g", "upper_ci"]
