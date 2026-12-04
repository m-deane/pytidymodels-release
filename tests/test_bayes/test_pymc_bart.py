"""BART as the Bayesian MARS counterpart: mars(engine="pymc") via pymc-bart."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")
pytest.importorskip("pymc_bart")

import py_parsnip.engines.pymc_bart  # noqa: F401  (registers the engine)
from py_parsnip import mars
from py_bayes.diagnostics import check_convergence

FAST = dict(draws=200, tune=200, chains=2, random_seed=13, progressbar=False)


def _data(n=200, seed=7):
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(-2, 2, n)
    x2 = rng.uniform(-2, 2, n)
    noise = rng.normal(size=n)
    y = np.maximum(0, x1) * 3 + np.maximum(0, -x2) * 2 + rng.normal(scale=0.3, size=n)
    return pd.DataFrame({"x1": x1, "x2": x2, "noise": noise, "y": y})


@pytest.fixture(scope="module")
def bart_fit():
    df = _data()
    return (
        mars(num_terms=30, engine="pymc")
        .set_args(**FAST)
        .fit(df.iloc[:180], "y ~ x1 + x2 + noise"),
        df,
    )


def test_recovers_noise_scale_and_inclusion(bart_fit):
    fit, _ = bart_fit
    sig = fit.fit_data["sigma_draws"]
    assert np.percentile(sig, 5) <= 0.3 * 1.6  # sigma is near the truth, not the raw y sd
    assert np.percentile(sig, 95) >= 0.3 * 0.8
    coefs = fit.extract_outputs()[1].set_index("term")
    assert "sigma" in coefs.index and fit.fit_data["n_trees"] == 30
    assert coefs.loc["x1", "estimate"] > coefs.loc["noise", "estimate"]


def test_predict_new_data(bart_fit):
    fit, df = bart_fit
    test = df.iloc[180:]
    pred = fit.predict(test, type="conf_int")
    assert len(pred) == 20 and {".pred", ".pred_lower", ".pred_upper"} <= set(pred.columns)
    truth = np.maximum(0, test["x1"]) * 3 + np.maximum(0, -test["x2"]) * 2
    assert np.sqrt(np.mean((pred[".pred"] - truth) ** 2)) < 0.8
    pi = fit.predict(test, type="pred_int")
    assert (
        (pi[".pred_upper"] - pi[".pred_lower"]) >= (pred[".pred_upper"] - pred[".pred_lower"])
    ).all()
    diag = check_convergence(fit, warn=False)
    assert {"rhat_ok", "ess_ok", "divergences_ok"} <= set(diag)


def test_prod_degree_warns():
    df = _data(60)
    with pytest.warns(UserWarning, match="BART"):
        mars(prod_degree=2, engine="pymc").set_args(draws=50, tune=50, chains=1, random_seed=1).fit(
            df, "y ~ x1 + x2"
        )
