"""Regression tests: garch_reg two-step ARMA-GARCH h>1 variance and conf_int alpha."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import stats as sps

pytest.importorskip("arch")

from py_parsnip import garch_reg  # noqa: E402


def _ma1_frames(theta=0.8, n=3000, n_train=2900, h=5, seed=0):
    rng = np.random.default_rng(seed)
    e = rng.standard_normal(n)
    y = e.copy()
    y[1:] += theta * e[:-1]
    df = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=n, freq="D"), "y": y})
    tr = df.iloc[:n_train]
    fut = pd.DataFrame(
        {"date": pd.date_range(tr["date"].iloc[-1] + pd.Timedelta(days=1), periods=h, freq="D")}
    )
    return tr, fut


@pytest.fixture(scope="module")
def ma1_fit():
    tr, fut = _ma1_frames()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = garch_reg(ma_order=1, mean="constant").fit(tr, "y ~ date")
    return fit, fut


def test_ma1_multistep_variance_matches_theory(ma1_fit):
    fit, fut = ma1_fit
    var = fit.predict(fut, type="numeric")[".pred_variance"].to_numpy()
    theta = 0.8
    # h=1 is the innovation variance (~1); h>=2 adds the propagated MA(1) shock: 1 + theta^2
    assert var[0] == pytest.approx(1.0, rel=0.1)
    for v in var[1:]:
        assert v == pytest.approx(1 + theta**2, rel=0.08)
    assert np.all(var[1:] > var[0] * 1.4)


def test_ma1_variance_matches_psi_weighted_garch_path(ma1_fit):
    fit, fut = ma1_fit
    h = len(fut)
    fd = fit.fit_data
    res, arma, s = fd["result"], fd["mean_result"], fd["scale"]
    sigma2 = np.asarray(res.forecast(horizon=h, reindex=False).variance.iloc[-1]) / s**2
    psi = np.r_[1.0, float(arma.maparams[0]), np.zeros(h - 2)]
    expected = [np.sum(psi[:k] ** 2 * sigma2[k - 1 :: -1]) for k in range(1, h + 1)]
    var = fit.predict(fut)[".pred_variance"].to_numpy()
    np.testing.assert_allclose(var, expected, rtol=1e-10)
    np.testing.assert_allclose(fit.predict(fut)[".pred_volatility"].to_numpy(), np.sqrt(var))


def test_conf_int_uses_corrected_variance_and_alpha(ma1_fit):
    fit, fut = ma1_fit
    widths = {}
    for a in (0.01, 0.05, 0.2):
        p = fit.predict(fut, type="conf_int", alpha=a)
        sd = np.sqrt(p[".pred_variance"].to_numpy())
        z = sps.norm.ppf(1 - a / 2)
        np.testing.assert_allclose(p[".pred_upper"] - p[".pred"], z * sd, rtol=1e-10)
        np.testing.assert_allclose(p[".pred"] - p[".pred_lower"], z * sd, rtol=1e-10)
        widths[a] = (p[".pred_upper"] - p[".pred_lower"]).to_numpy()
    assert np.all(widths[0.01] > widths[0.05]) and np.all(widths[0.05] > widths[0.2])


def test_conf_int_default_is_95_percent(ma1_fit):
    fit, fut = ma1_fit
    p = fit.predict(fut, type="conf_int")
    z = (p[".pred_upper"] - p[".pred"]) / np.sqrt(p[".pred_variance"])
    np.testing.assert_allclose(z, sps.norm.ppf(0.975), rtol=1e-10)


def test_conf_int_rejects_multiple_alphas(ma1_fit):
    fit, fut = ma1_fit
    with pytest.raises(ValueError, match="single alpha"):
        fit.predict(fut, type="conf_int", alpha=[0.05, 0.1])


def test_conf_int_alpha_on_plain_garch_t_errors():
    rng = np.random.default_rng(3)
    n = 800
    df = pd.DataFrame(
        {"date": pd.date_range("2001-01-01", periods=n, freq="D"), "y": rng.standard_t(6, n)}
    )
    fut = pd.DataFrame(
        {"date": pd.date_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=3, freq="D")}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = garch_reg(distribution="t").fit(df, "y ~ date")
    nu = float(fit.fit_data["result"].params["nu"])
    p = fit.predict(fut, type="conf_int", alpha=0.1)
    z = sps.t.ppf(0.95, nu) * np.sqrt((nu - 2) / nu)
    np.testing.assert_allclose(
        p[".pred_upper"] - p[".pred"], z * np.sqrt(p[".pred_variance"]), rtol=1e-10
    )
