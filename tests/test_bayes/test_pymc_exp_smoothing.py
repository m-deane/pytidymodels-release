"""Bayesian ETS / LGT: exp_smoothing(engine="pymc") on seeded simulated state-space data."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

import py_parsnip.engines.pymc_exp_smoothing  # noqa: F401  (registers the engine)
from py_parsnip import exp_smoothing
from py_bayes.diagnostics import check_convergence

FAST = dict(draws=200, tune=200, chains=2, random_seed=3, progressbar=False)


def _local_level(n=400, alpha=0.3, seed=2):
    rng = np.random.default_rng(seed)
    level, y = 10.0, []
    for _ in range(n):
        e = rng.standard_normal()
        y.append(level + e)
        level += alpha * e
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"), "y": y})


@pytest.fixture(scope="module")
def ets_fit():
    df = _local_level()
    return exp_smoothing(engine="pymc").set_args(**FAST).fit(df.iloc[:390], "y ~ date"), df


def test_recovers_smoothing_parameter(ets_fit):
    fit, _ = ets_fit
    a = fit.fit_data["posterior_samples"].posterior["alpha"].values.ravel()
    assert np.percentile(a, 5) <= 0.3 <= np.percentile(a, 95)
    coefs = fit.extract_outputs()[1].set_index("term")
    assert {"alpha", "sigma"} <= set(coefs.index)
    assert coefs.loc["sigma", "lower_ci"] < 1.0 < coefs.loc["sigma", "upper_ci"]


def test_forecast_horizon_and_intervals(ets_fit):
    fit, df = ets_fit
    pred = fit.predict(df.iloc[390:], type="conf_int")
    assert len(pred) == 10
    assert (pred[".pred_lower"] < pred[".pred"]).all() and (
        pred[".pred"] < pred[".pred_upper"]
    ).all()
    width = (pred[".pred_upper"] - pred[".pred_lower"]).to_numpy()
    assert width[-1] > width[0]
    q = fit.predict(df.iloc[390:], type="quantile", alpha=[0.1, 0.9])
    assert q.shape == (10, 3)
    diag = check_convergence(fit, warn=False)
    assert {"rhat_ok", "ess_ok", "divergences_ok"} <= set(diag)


def test_multiplicative_and_exog_rejected():
    df = _local_level(40)
    with pytest.raises(NotImplementedError):
        exp_smoothing(error="multiplicative", engine="pymc").set_args(**FAST).fit(df, "y ~ date")
    df["x"] = 1.0
    with pytest.raises(ValueError, match="univariate"):
        exp_smoothing(engine="pymc").set_args(**FAST).fit(df, "y ~ x + date")


@pytest.mark.slow
def test_damped_trend_seasonal():
    rng = np.random.default_rng(4)
    n, m = 96, 12
    t = np.arange(n)
    y = 50 + 0.3 * t + 5 * np.sin(2 * np.pi * t / m) + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame({"date": pd.date_range("2015-01-01", periods=n, freq="MS"), "y": y})
    spec = exp_smoothing(
        seasonal_period=m, trend="additive", season="additive", damping=True, engine="pymc"
    ).set_args(**FAST)
    fit = spec.fit(df.iloc[:84], "y ~ date")
    coefs = fit.extract_outputs()[1].set_index("term")
    assert {"alpha", "beta", "gamma", "phi"} <= set(coefs.index)
    pred = fit.predict(df.iloc[84:], type="conf_int")
    actual = df["y"].iloc[84:].to_numpy()
    cover = ((actual >= pred[".pred_lower"]) & (actual <= pred[".pred_upper"])).mean()
    assert cover >= 0.75
    assert np.sqrt(np.mean((actual - pred[".pred"]) ** 2)) < 4.0


@pytest.mark.slow
def test_lgt_trend():
    rng = np.random.default_rng(6)
    n = 80
    y = 20 + 2.0 * np.arange(n) ** 0.9 + rng.normal(scale=1.0, size=n)
    df = pd.DataFrame({"date": pd.date_range("2018-01-01", periods=n, freq="MS"), "y": y})
    fit = (
        exp_smoothing(engine="pymc")
        .set_args(trend_type="lgt", **FAST)
        .fit(df.iloc[:72], "y ~ date")
    )
    coefs = fit.extract_outputs()[1].set_index("term")
    assert {"coef_trend", "pow_trend", "loc_trend_fract", "nu"} <= set(coefs.index)
    pred = fit.predict(df.iloc[72:], type="conf_int")
    assert len(pred) == 8
    assert pred[".pred"].iloc[-1] > df["y"].iloc[71]  # trend continues upward
