"""Review 428 M2: stoch_vol_reg(pymc) in-sample variance must be causal (no look-ahead).

The in-sample ``conditional_variance`` / ``fitted_sd`` / train ``qlike`` used to be the
full-sample smoothed ``E[exp(h_t) | r_1..r_n]``. They are now the one-step-ahead predictive
``E[exp(h_t) | r_1..r_{t-1}, theta]`` from a per-draw particle filter.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pymc")

from py_parsnip.engines._pymc_ts_common import flat_draws, subsample_index
from py_parsnip.engines.arch_garch import _qlike
from py_parsnip.engines.pymc_stoch_vol import one_step_variance
from py_parsnip.models.stoch_vol_reg import stoch_vol_reg

FAST = dict(draws=150, tune=150, chains=2, random_seed=11, progressbar=False)


def _sv(n=200, mu_h=-1.0, phi=0.9, sigma_h=0.4, seed=4):
    rng = np.random.default_rng(seed)
    h = np.empty(n)
    h[0] = mu_h + sigma_h / np.sqrt(1 - phi**2) * rng.standard_normal()
    for t in range(1, n):
        h[t] = mu_h + phi * (h[t - 1] - mu_h) + sigma_h * rng.standard_normal()
    r = np.exp(h / 2) * rng.standard_normal(n)
    return pd.DataFrame({"date": pd.date_range("2020-01-01", periods=n, freq="D"), "r": r})


def _filter_inputs(fit):
    """Rebuild the filter inputs the engine used: draw subsample, standardised residuals."""
    fd = fit.fit_data
    trace = fd["posterior_samples"]
    r = np.asarray(fd["y_train"], dtype=float)
    scale = float(np.std(r))
    total = flat_draws(trace, "phi").shape[0]
    idx = subsample_index(total, 200, FAST["random_seed"])
    resid = r[None, :] / scale - flat_draws(trace, "mean_z")[idx]
    params = (
        flat_draws(trace, "mu_h_z")[idx],
        flat_draws(trace, "phi")[idx],
        flat_draws(trace, "sigma_h")[idx],
    )
    return resid, params, scale


@pytest.fixture(scope="module")
def sv_fit():
    df = _sv()
    return stoch_vol_reg().set_engine("pymc", **FAST).fit(df, "r ~ date")


def test_filter_is_causal_unit():
    rng = np.random.default_rng(0)
    D, n = 20, 60
    resid = rng.standard_normal((D, n))
    mu_h = rng.normal(-0.5, 0.2, D)
    phi = rng.uniform(0.8, 0.97, D)
    sig = rng.uniform(0.2, 0.5, D)
    base = one_step_variance(resid, mu_h, phi, sig, None, 100, 3)
    t = 30
    altered = resid.copy()
    altered[:, t:] *= 25.0  # huge volatility burst from row t onwards
    out = one_step_variance(altered, mu_h, phi, sig, None, 100, 3)
    np.testing.assert_array_equal(out[: t + 1], base[: t + 1])
    assert out[t + 1] > base[t + 1]  # past data does move the variance
    # Student-t branch is causal too
    nu = rng.uniform(5, 20, D)
    bt = one_step_variance(resid, mu_h, phi, sig, nu, 100, 3)
    at = one_step_variance(altered, mu_h, phi, sig, nu, 100, 3)
    np.testing.assert_array_equal(at[: t + 1], bt[: t + 1])


def test_filter_matches_closed_form_when_phi_zero():
    # With phi = 0 the h_t are iid, so the predictive moment is exactly exp(mu_h + s^2/2).
    rng = np.random.default_rng(1)
    D, n = 5, 40
    mu_h = np.linspace(-1, 0, D)
    sig = np.full(D, 0.3)
    out = one_step_variance(rng.standard_normal((D, n)), mu_h, np.zeros(D), sig, None, 50, 0)
    np.testing.assert_allclose(out, np.mean(np.exp(mu_h + 0.5 * sig**2)), rtol=1e-12)


def test_in_sample_variance_has_no_look_ahead(sv_fit):
    fd = sv_fit.fit_data
    cond_var = fd["cond_var"]
    resid, (mu_h, phi, sig), scale = _filter_inputs(sv_fit)
    # Row 0 is the stationary prior moment and uses no data. A smoothed estimate would
    # depend on r_0, r_1, ...
    expected0 = np.mean(np.exp(mu_h + 0.5 * sig**2 / (1 - phi**2))) * scale**2
    np.testing.assert_allclose(cond_var[0], expected0, rtol=1e-10)
    # The stored variance is the filter output on the fitted draws
    seed = FAST["random_seed"]
    rebuilt = one_step_variance(resid, mu_h, phi, sig, None, 200, seed) * scale**2
    np.testing.assert_allclose(cond_var, rebuilt, rtol=1e-10)
    # Changing the returns after t leaves the in-sample variance up to t unchanged
    t = 120
    altered = resid.copy()
    altered[:, t:] = 30.0 * altered[:, t:]
    alt = one_step_variance(altered, mu_h, phi, sig, None, 200, seed) * scale**2
    np.testing.assert_array_equal(alt[: t + 1], rebuilt[: t + 1])
    # The fitted_sd used for in-sample intervals and the train qlike use this variance
    np.testing.assert_allclose(fd["fitted_sd"], np.sqrt(cond_var))
    r = np.asarray(fd["y_train"], dtype=float)
    stats = sv_fit.extract_outputs()[2]
    q = stats[(stats["metric"] == "qlike") & (stats["split"] == "train")]["value"].iloc[0]
    np.testing.assert_allclose(float(q), _qlike(cond_var, (r - fd["fitted"]) ** 2), rtol=1e-10)


def test_in_sample_interval_uses_one_step_sd(sv_fit):
    df = _sv()
    pred = sv_fit.predict(df, type="conf_int")
    half = (pred[".pred_upper"] - pred[".pred_lower"]).to_numpy() / 2.0
    sd = sv_fit.fit_data["fitted_sd"]
    ratio = half / sd
    assert np.allclose(ratio, ratio[0], rtol=1e-8)  # a constant z multiplier


def _grid_filter(e, mu, phi, s, nu=None):
    """Deterministic reference: the one-step predictive E[exp(h_t)] on a fine h grid."""
    from scipy.stats import norm, t as student_t

    g = np.linspace(-8.0, 7.0, 3000)
    pred = norm.pdf(g, mu, s / np.sqrt(1 - phi**2))
    pred /= pred.sum()
    K = norm.pdf(g[None, :], mu + phi * (g[:, None] - mu), s)
    K /= K.sum(axis=1, keepdims=True)
    out = []
    filt = pred  # posterior at t-1; overwritten before first use
    for i in range(len(e)):
        if i > 0:
            pred = filt @ K
        out.append((pred * np.exp(g)).sum())
        if nu is None:
            lik = norm.pdf(e[i], 0, np.exp(g / 2))
        else:
            lik = student_t.pdf(e[i], nu, 0, np.exp(g / 2) * np.sqrt((nu - 2) / nu))
        filt = pred * lik
        filt /= filt.sum()
    return np.array(out)


@pytest.mark.parametrize("nu", [None, 5.0])
def test_filter_matches_grid_reference(nu):
    # Checks the likelihood weighting and the transition, which phi=0 cannot (verifier add).
    mu, phi, s, n = -0.5, 0.9, 0.4, 60
    rng = np.random.default_rng(2)
    h = np.empty(n)
    h[0] = mu + s / np.sqrt(1 - phi**2) * rng.standard_normal()
    for i in range(1, n):
        h[i] = mu + phi * (h[i - 1] - mu) + s * rng.standard_normal()
    e = np.exp(h / 2) * rng.standard_normal(n)
    nu_arr = None if nu is None else np.array([nu])
    pf = one_step_variance(
        e[None, :], np.array([mu]), np.array([phi]), np.array([s]), nu_arr, 100000, 0
    )
    np.testing.assert_allclose(pf, _grid_filter(e, mu, phi, s, nu), rtol=0.02)


def test_filter_rejects_zero_particles():
    with pytest.raises(ValueError, match="filter_particles"):
        one_step_variance(
            np.zeros((2, 40)), np.zeros(2), np.full(2, 0.9), np.full(2, 0.3), None, 0, 0
        )
