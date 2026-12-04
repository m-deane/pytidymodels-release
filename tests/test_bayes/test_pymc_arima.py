"""Bayesian SARIMA: arima_reg(engine="pymc") on seeded simulated ARMA data."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

import py_parsnip.engines.pymc_arima  # noqa: F401  (registers the engine)
from py_parsnip import arima_reg
from py_parsnip.engines.pymc_arima import apply_diff, diff_poly, expand_lag_poly
from py_bayes.diagnostics import check_convergence

FAST = dict(draws=200, tune=200, chains=2, random_seed=11, progressbar=False)


def _ar1(n=400, phi=0.6, c=5.0, seed=2):
    rng = np.random.default_rng(seed)
    u = np.zeros(n)
    e = rng.standard_normal(n)
    for t in range(1, n):
        u[t] = phi * u[t - 1] + e[t]
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"), "y": c + u})


@pytest.fixture(scope="module")
def ar1_fit():
    df = _ar1()
    spec = arima_reg(non_seasonal_ar=1, engine="pymc").set_args(**FAST)
    return spec.fit(df.iloc[:380], "y ~ date"), df


def test_registered_and_recovers_ar_coefficient(ar1_fit):
    fit, _ = ar1_fit
    _, coefs, _ = fit.extract_outputs()
    assert {"term", "estimate", "std_error", "lower_ci", "upper_ci"} <= set(coefs.columns)
    ar = coefs.set_index("term").loc["ar1"]
    lo = np.percentile(fit.fit_data["posterior_samples"].posterior["ar"].values[..., 0], 5)
    hi = np.percentile(fit.fit_data["posterior_samples"].posterior["ar"].values[..., 0], 95)
    assert lo <= 0.6 <= hi
    assert 0.3 < ar["estimate"] < 0.9
    # posterior mean agrees with the conditional least-squares AR(1) slope of the sample
    y = fit.fit_data["y_train"] - fit.fit_data["y_train"].mean()
    assert abs(ar["estimate"] - np.polyfit(y[:-1], y[1:], 1)[0]) < 0.05
    sigma = coefs.set_index("term").loc["sigma", "estimate"]
    assert 0.8 < sigma < 1.25


def test_forecast_horizon_and_intervals(ar1_fit):
    fit, df = ar1_fit
    pred = fit.predict(df.iloc[380:], type="conf_int")
    assert len(pred) == 20
    assert {".pred", ".pred_lower", ".pred_upper"} <= set(pred.columns)
    assert np.all(pred[".pred_lower"] < pred[".pred"]) and np.all(
        pred[".pred"] < pred[".pred_upper"]
    )
    width = (pred[".pred_upper"] - pred[".pred_lower"]).to_numpy()
    assert width[-1] > width[0]  # AR forecast uncertainty grows with horizon
    # long-horizon forecast reverts towards the process mean (5)
    assert abs(pred[".pred"].iloc[-1] - 5.0) < 1.0


def test_numeric_and_in_sample_predictions(ar1_fit):
    fit, df = ar1_fit
    pred = fit.predict(df.iloc[300:380])
    assert len(pred) == 80 and np.isfinite(pred[".pred"]).all()
    outputs, _, stats = fit.extract_outputs()
    assert (outputs["split"] == "train").sum() == 380
    assert {"max_rhat", "min_ess_bulk", "n_divergences"} <= set(stats["metric"])


def test_convergence_keys(ar1_fit):
    fit, _ = ar1_fit
    diag = check_convergence(fit, warn=False)
    for key in ("rhat_ok", "ess_ok", "divergences_ok"):
        assert key in diag
    assert diag["max_rhat"] < 1.1


def test_lag_polynomial_helpers():
    # (1 - B)(1 - B^4) = 1 - B - B^4 + B^5
    np.testing.assert_allclose(diff_poly(1, 1, 4), [1, -1, 0, 0, -1, 1])
    x = np.arange(10.0) ** 2
    np.testing.assert_allclose(apply_diff(x, diff_poly(1, 0, 1)), np.diff(x))
    # (1 - 0.5B)(1 - 0.3B^2): lags 1..3 -> [-0.5, -0.3, 0.15]
    np.testing.assert_allclose(expand_lag_poly([0.5], [0.3], 2, -1.0), [-0.5, -0.3, 0.15])


def test_seasonal_order_requires_period():
    df = _ar1(60)
    with pytest.raises(ValueError, match="seasonal_period"):
        arima_reg(seasonal_ar=1, engine="pymc").set_args(**FAST).fit(df, "y ~ date")


@pytest.mark.slow
def test_seasonal_differenced_arma_with_exog():
    rng = np.random.default_rng(3)
    n, s = 160, 4
    x = rng.normal(size=n)
    e = rng.normal(scale=0.5, size=n)
    w = np.zeros(n)
    for t in range(1, n):
        w[t] = 0.5 * w[t - 1] + e[t] + 0.3 * e[t - 1]
    season = np.tile([2.0, -1.0, 0.5, -1.5], n // s)
    y = np.cumsum(w) + season + 1.5 * x
    df = pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="W"), "x": x, "y": y})
    spec = arima_reg(
        seasonal_period=s,
        non_seasonal_ar=1,
        non_seasonal_differences=1,
        non_seasonal_ma=1,
        seasonal_differences=1,
        with_intercept=False,
        engine="pymc",
    ).set_args(**FAST)
    fit = spec.fit(df.iloc[:148], "y ~ x + date")
    coefs = fit.extract_outputs()[1].set_index("term")
    assert coefs.loc["x", "lower_ci"] < 1.5 < coefs.loc["x", "upper_ci"]
    pred = fit.predict(df.iloc[148:], type="conf_int")
    assert len(pred) == 12
    cover = (
        (df["y"].iloc[148:].to_numpy() >= pred[".pred_lower"].to_numpy())
        & (df["y"].iloc[148:].to_numpy() <= pred[".pred_upper"].to_numpy())
    ).mean()
    assert cover >= 0.75
