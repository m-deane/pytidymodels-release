"""garch_multivariate_reg (CCC / DCC multivariate GARCH, mgarch engine)."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")

import py_parsnip.engines.mgarch_dcc  # noqa: F401  (registers the engine)
from py_parsnip.models.garch_multivariate_reg import garch_multivariate_reg

NAMES = ["r1", "r2", "r3"]
TRUE_RBAR = np.array([[1.0, 0.5, 0.3], [0.5, 1.0, 0.2], [0.3, 0.2, 1.0]])
OMEGA, ALPHA, BETA = 0.05, 0.08, 0.90


def _simulate(n, a, b, seed, burn=500):
    """Returns from GARCH(1,1) margins with DCC(a, b) correlation (a=b=0 -> CCC)."""
    rng = np.random.default_rng(seed)
    k = len(NAMES)
    chol_rbar = np.linalg.cholesky(TRUE_RBAR)
    total = n + burn
    h = np.full(k, OMEGA / (1 - ALPHA - BETA))
    eps_prev = np.zeros(k)
    Q = TRUE_RBAR.copy()
    z_prev = chol_rbar @ rng.standard_normal(k)
    out = np.empty((total, k))
    for t in range(total):
        Q = (1 - a - b) * TRUE_RBAR + a * np.outer(z_prev, z_prev) + b * Q
        d = np.sqrt(np.diag(Q))
        R = Q / np.outer(d, d)
        z = np.linalg.cholesky(R) @ rng.standard_normal(k)
        h = OMEGA + ALPHA * eps_prev**2 + BETA * h
        eps = np.sqrt(h) * z
        out[t] = eps
        eps_prev, z_prev = eps, z
    out = out[burn:]
    frame = pd.DataFrame(out + 0.02, columns=NAMES)
    frame.insert(0, "date", pd.date_range("2015-01-01", periods=n, freq="D"))
    return frame


@pytest.fixture(scope="module")
def dcc_data():
    return _simulate(2500, a=0.05, b=0.90, seed=11)


@pytest.fixture(scope="module")
def ccc_data():
    return _simulate(2500, a=0.0, b=0.0, seed=12)


@pytest.fixture(scope="module")
def dcc_fit(dcc_data):
    return garch_multivariate_reg(type="dcc").fit(dcc_data, "r1 + r2 + r3 ~ date")


def _future(data, h):
    start = pd.Timestamp(data["date"].iloc[-1]) + pd.DateOffset(days=1)
    return pd.DataFrame({"date": pd.date_range(start, periods=h, freq="D")})


def test_dcc_recovers_true_a_b(dcc_fit):
    _, coefs, _ = dcc_fit.extract_outputs()
    a = coefs.loc[coefs["variable"] == "dcc_a[1]", "coefficient"].item()
    b = coefs.loc[coefs["variable"] == "dcc_b[1]", "coefficient"].item()
    assert abs(a - 0.05) < 0.025
    assert abs(b - 0.90) < 0.05
    assert a + b < 1


def test_dcc_univariate_params_and_rbar(dcc_fit):
    _, coefs, _ = dcc_fit.extract_outputs()
    for name in NAMES:
        alpha = coefs.loc[coefs["variable"] == f"{name}_alpha[1]", "coefficient"].item()
        beta = coefs.loc[coefs["variable"] == f"{name}_beta[1]", "coefficient"].item()
        assert abs(alpha - ALPHA) < 0.04
        assert abs(beta - BETA) < 0.05
    r12 = coefs.loc[coefs["variable"] == "rbar[r1,r2]", "coefficient"].item()
    assert abs(r12 - 0.5) < 0.08


def test_ccc_correlation_matrix_recovered(ccc_data):
    fit = garch_multivariate_reg(type="ccc").fit(ccc_data, "r1 + r2 + r3 ~ date")
    _, coefs, _ = fit.extract_outputs()
    for i in range(3):
        for j in range(i + 1, 3):
            est = coefs.loc[
                coefs["variable"] == f"rho[{NAMES[i]},{NAMES[j]}]", "coefficient"
            ].item()
            assert abs(est - TRUE_RBAR[i, j]) < 0.05
    assert not coefs["variable"].str.startswith("dcc_").any()
    corr = fit.fit_data["cond_corr"]
    # CCC: every timestep carries the same matrix
    assert np.allclose(corr[0], corr[-1])


def test_in_sample_correlations_valid_and_covariance_psd(dcc_fit):
    corr = dcc_fit.fit_data["cond_corr"]
    cov = dcc_fit.fit_data["cond_cov"]
    assert corr.shape == (2500, 3, 3)
    assert np.all(corr <= 1 + 1e-12) and np.all(corr >= -1 - 1e-12)
    assert np.allclose(np.diagonal(corr, axis1=1, axis2=2), 1.0)
    assert np.linalg.eigvalsh(cov).min() > 0
    # correlations genuinely vary under DCC
    assert corr[:, 0, 1].std() > 0.02


def test_forecast_shapes_and_validity(dcc_fit, dcc_data):
    h = 10
    future = _future(dcc_data, h)
    pred = dcc_fit.predict(future)
    assert len(pred) == h
    for name in NAMES:
        for suffix in ("", "_variance", "_volatility"):
            assert f".pred_{name}{suffix}" in pred.columns
        var = pred[f".pred_{name}_variance"].to_numpy()
        vol = pred[f".pred_{name}_volatility"].to_numpy()
        assert np.all(var > 0)
        assert np.allclose(vol, np.sqrt(var))
        # constant mean model: mean forecast equals estimated mu
        assert np.allclose(pred[f".pred_{name}"], pred[f".pred_{name}"].iloc[0])

    corr = dcc_fit.predict(future, type="correlation")
    assert len(corr) == h * 3
    assert {"series_1", "series_2", ".pred_correlation"} <= set(corr.columns)
    assert corr[".pred_correlation"].between(-1, 1).all()

    cov = dcc_fit.predict(future, type="covariance")
    assert len(cov) == h * 6
    for step in range(1, h + 1):
        block = cov[cov[".step"] == step]
        mat = np.zeros((3, 3))
        for _, row in block.iterrows():
            i, j = NAMES.index(row["series_1"]), NAMES.index(row["series_2"])
            mat[i, j] = mat[j, i] = row[".pred_covariance"]
        assert np.linalg.eigvalsh(mat).min() > 0
        diag = [pred[f".pred_{n}_variance"].iloc[step - 1] for n in NAMES]
        assert np.allclose(np.diag(mat), diag)


def test_dcc_correlation_forecast_mean_reverts(dcc_fit, dcc_data):
    corr = dcc_fit.predict(_future(dcc_data, 300), type="correlation")
    pair = corr[(corr["series_1"] == "r1") & (corr["series_2"] == "r2")]
    rbar = dcc_fit.fit_data["rbar"][0, 1]
    first = pair[".pred_correlation"].iloc[0]
    last = pair[".pred_correlation"].iloc[-1]
    assert abs(last - rbar) <= abs(first - rbar) + 1e-12
    assert abs(last - rbar) < 0.01


def test_conf_int_brackets_mean(dcc_fit, dcc_data):
    pred = dcc_fit.predict(_future(dcc_data, 5), type="conf_int", alpha=0.1)
    for name in NAMES:
        lo, mid, hi = (pred[f".pred_{name}{s}"] for s in ("_lower", "", "_upper"))
        assert (lo < mid).all() and (mid < hi).all()


def test_extract_outputs_structure(dcc_fit):
    outputs, coefs, stats = dcc_fit.extract_outputs()
    assert set(outputs["outcome_variable"]) == set(NAMES)
    assert len(outputs) == 3 * 2500
    assert {"actuals", "fitted", "residuals", "fitted_variance", "fitted_volatility"} <= set(
        outputs.columns
    )
    assert "outcome_variable" in coefs.columns
    metrics = dict(zip(stats["metric"], stats["value"]))
    for key in ("log_likelihood", "aic", "bic", "n_params", "dcc_persistence"):
        assert key in metrics
    ll = metrics["log_likelihood"]
    k = metrics["n_params"]
    assert np.isclose(metrics["aic"], -2 * ll + 2 * k)
    assert np.isclose(metrics["bic"], -2 * ll + k * np.log(2500))
    assert np.isfinite(ll)


def test_dcc_beats_ccc_on_dcc_data(dcc_fit, dcc_data):
    ccc = garch_multivariate_reg(type="ccc").fit(dcc_data, "r1 + r2 + r3 ~ date")
    ll = lambda f: dict(zip(f.extract_outputs()[2]["metric"], f.extract_outputs()[2]["value"]))[
        "log_likelihood"
    ]
    assert ll(dcc_fit) > ll(ccc)


def test_deterministic(dcc_data):
    sub = dcc_data.iloc[:800]
    f1 = garch_multivariate_reg().fit(sub, "r1 + r2 + r3 ~ date")
    f2 = garch_multivariate_reg().fit(sub, "r1 + r2 + r3 ~ date")
    c1 = f1.extract_outputs()[1]
    c2 = f2.extract_outputs()[1]
    np.testing.assert_array_equal(c1["coefficient"].to_numpy(), c2["coefficient"].to_numpy())
    p1 = f1.predict(_future(sub, 4), type="correlation")
    p2 = f2.predict(_future(sub, 4), type="correlation")
    pd.testing.assert_frame_equal(p1, p2)


def test_student_t_and_higher_orders(dcc_data):
    sub = dcc_data.iloc[:1000]
    fit = garch_multivariate_reg(distribution="t", a_order=2, b_order=1, p=1, q=2).fit(
        sub, "r1 + r2 + r3 ~ date"
    )
    _, coefs, _ = fit.extract_outputs()
    assert (coefs["variable"] == "r1_nu").any()
    assert (coefs["variable"] == "dcc_a[2]").any()
    assert (coefs["variable"] == "r2_beta[2]").any()
    a_b = coefs.loc[coefs["variable"].str.startswith("dcc_"), "coefficient"]
    assert (a_b >= 0).all() and a_b.sum() < 1
    pred = fit.predict(_future(sub, 3), type="conf_int")
    assert np.isfinite(pred.to_numpy()).all()


def test_two_series_minimum_and_validation(dcc_data):
    with pytest.raises(ValueError, match="at least 2"):
        garch_multivariate_reg().fit(dcc_data, "r1 ~ date")
    with pytest.raises(ValueError, match="type"):
        garch_multivariate_reg(type="gogarch")
    with pytest.raises(ValueError, match="distribution"):
        garch_multivariate_reg(distribution="ged")
    with pytest.raises(ValueError, match="a_order"):
        garch_multivariate_reg(a_order=0)
    with pytest.raises(ValueError, match="exogenous"):
        data = dcc_data.assign(x=np.arange(len(dcc_data), dtype=float))
        garch_multivariate_reg().fit(data, "r1 + r2 ~ x + date")
    with pytest.raises(ValueError, match="type"):
        fit = garch_multivariate_reg(type="ccc").fit(dcc_data.iloc[:300], "r1 + r2 ~ date")
        fit.predict(_future(dcc_data.iloc[:300], 2), type="quantile")
