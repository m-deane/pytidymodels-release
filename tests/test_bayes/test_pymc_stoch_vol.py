"""Stochastic volatility: stoch_vol_reg(engine="pymc") on seeded simulated SV data."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

import py_parsnip.engines.pymc_stoch_vol  # noqa: F401  (registers the engine)
from py_parsnip.models.stoch_vol_reg import stoch_vol_reg
from py_bayes.diagnostics import check_convergence

FAST = dict(draws=200, tune=200, chains=2, random_seed=7, progressbar=False)


def _sv(n=500, mu_h=-1.0, phi=0.9, sigma_h=0.4, seed=4):
    rng = np.random.default_rng(seed)
    h = np.empty(n)
    h[0] = mu_h + sigma_h / np.sqrt(1 - phi**2) * rng.standard_normal()
    for t in range(1, n):
        h[t] = mu_h + phi * (h[t - 1] - mu_h) + sigma_h * rng.standard_normal()
    r = np.exp(h / 2) * rng.standard_normal(n)
    df = pd.DataFrame({"date": pd.date_range("2019-01-01", periods=n, freq="D"), "r": r})
    return df, h


@pytest.fixture(scope="module")
def sv_fit():
    df, h = _sv()
    return stoch_vol_reg().set_engine("pymc", **FAST).fit(df.iloc[:480], "r ~ date"), df, h


def test_spec_validation():
    spec = stoch_vol_reg()
    assert spec.model_type == "stoch_vol_reg" and spec.engine == "pymc"
    assert spec.args["distribution"] == "normal"
    with pytest.raises(ValueError):
        stoch_vol_reg(mean="ar")
    with pytest.raises(ValueError):
        stoch_vol_reg(distribution="ged")


def test_recovers_log_variance_level(sv_fit):
    fit, _, h = sv_fit
    coefs = fit.extract_outputs()[1].set_index("term")
    assert {"mu", "mu_h", "phi", "sigma_h"} <= set(coefs.index)
    trace = fit.fit_data["posterior_samples"]
    scale = float(np.std(fit.fit_data["y_train"]))
    mu_h = trace.posterior["mu_h_z"].values.ravel() + 2 * np.log(scale)
    assert np.percentile(mu_h, 5) <= -1.0 <= np.percentile(mu_h, 95)
    phi = trace.posterior["phi"].values.ravel()
    assert np.percentile(phi, 5) <= 0.9 <= np.percentile(phi, 95)
    # latent log-variance path tracks the truth
    lv = fit.fit_data["extra_outputs"]["log_variance"]
    assert np.corrcoef(lv, h[:480])[0, 1] > 0.6


def test_forecast_columns(sv_fit):
    fit, df, _ = sv_fit
    pred = fit.predict(df.iloc[480:], type="conf_int")
    assert len(pred) == 20
    for col in (".pred", ".pred_lower", ".pred_upper", ".pred_variance", ".pred_volatility"):
        assert col in pred.columns and np.isfinite(pred[col]).all()
    assert (pred[".pred_upper"] > pred[".pred_lower"]).all()
    diag = check_convergence(fit, warn=False)
    assert {"rhat_ok", "ess_ok", "divergences_ok"} <= set(diag)


@pytest.mark.slow
def test_student_t_and_log_return():
    df, _ = _sv(n=400, seed=9)
    df["price"] = 100 * np.exp(np.cumsum(df["r"]) / 100)
    spec = stoch_vol_reg(distribution="t", return_type="log_return").set_engine("pymc", **FAST)
    fit = spec.fit(df[["date", "price"]], "price ~ date")
    coefs = fit.extract_outputs()[1].set_index("term")
    assert "nu" in coefs.index
    assert np.isnan(fit.fit_data["fitted"][0])
