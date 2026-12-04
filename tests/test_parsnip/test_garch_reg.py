"""garch_reg: GARCH variance forecasting on the arch engine (L-6)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("arch")

from py_parsnip import garch_reg  # noqa: E402
from py_parsnip.engine_registry import ENGINE_REGISTRY  # noqa: E402

DATA = (
    Path(__file__).resolve().parents[2]
    / "_md"
    / "__data"
    / "all_commodities_futures_collection.csv"
)


def _simulate_garch(n=3000, omega=0.05, alpha=0.1, beta=0.85, seed=0):
    """Known-answer data: simulated GARCH(1,1) with normal errors."""
    rng = np.random.default_rng(seed)
    h = omega / (1 - alpha - beta)
    r = np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = omega + alpha * r[t] ** 2 + beta * h
    return pd.DataFrame({"date": pd.bdate_range("2000-01-03", periods=n), "r": r})


@pytest.fixture(scope="module")
def crude():
    if not DATA.is_file():
        pytest.skip("gitignored commodities series is not in this checkout")
    d = pd.read_csv(DATA, parse_dates=["date"])
    d = d[d["commodity"].str.contains("Crude")]
    d = d[d["ticker"] == d["ticker"].iloc[0]].sort_values("date")
    return d[["date", "close"]].rename(columns={"close": "price"}).reset_index(drop=True)


def test_registered():
    assert ("garch_reg", "arch") in ENGINE_REGISTRY or "garch_reg" in str(ENGINE_REGISTRY)


def test_spec_validation():
    with pytest.raises(ValueError):
        garch_reg(distribution="cauchy")
    with pytest.raises(ValueError):
        garch_reg(mean="bad")
    assert garch_reg(p=2, q=1).args["p"] == 2


def test_known_answer_parameter_recovery():
    df = _simulate_garch()
    fit = garch_reg(mean="zero").fit(df, "r ~ date")
    _, coef, stats = fit.extract_outputs()
    c = coef.set_index("variable")["coefficient"]
    assert c["omega"] == pytest.approx(0.05, abs=0.03)
    assert c["alpha[1]"] == pytest.approx(0.10, abs=0.04)
    assert c["beta[1]"] == pytest.approx(0.85, abs=0.06)
    s = stats[stats["split"] == "train"].set_index("metric")["value"]
    assert float(s["persistence"]) == pytest.approx(0.95, abs=0.05)
    assert {"log_likelihood", "aic", "bic", "qlike"} <= set(stats["metric"])


def test_three_dataframes_and_variance_columns():
    df = _simulate_garch(800)
    fit = garch_reg(distribution="t").fit(df, "r ~ date")
    outputs, coef, stats = fit.extract_outputs()
    assert {"actuals", "fitted", "residuals", "split", "conditional_variance"} <= set(outputs)
    assert (outputs["conditional_variance"] > 0).all()
    assert "nu" in set(coef["variable"])
    assert {"metric", "value", "split"} <= set(stats.columns)


def test_variance_forecast_columns_and_intervals():
    df = _simulate_garch(1000)
    fit = garch_reg().fit(df, "r ~ date")
    fut = pd.DataFrame(
        {"date": pd.bdate_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=10)}
    )
    p = fit.predict(fut, type="conf_int")
    assert len(p) == 10
    assert (p[".pred_variance"] > 0).all()
    assert (p[".pred_upper"] > p[".pred_lower"]).all()
    # analytic GARCH variance forecast mean-reverts monotonically toward the long-run level
    assert (
        p[".pred_volatility"].is_monotonic_increasing
        or p[".pred_volatility"].is_monotonic_decreasing
    )


def test_log_returns_reject_non_positive_prices(crude):
    assert (crude["price"] <= 0).any(), "real crude series should contain the 2020 negative print"
    with pytest.raises(ValueError, match="strictly positive"):
        garch_reg(return_type="log_return").fit(crude, "price ~ date")


def test_real_crude_garch_beats_constant_variance_and_var_breach(crude):
    """Qualitative reproduction of the Crude Oil variance-forecast result."""
    pre = crude[crude["date"] < "2020-04-01"].reset_index(drop=True)
    n_test = 750
    train, test = pre.iloc[:-n_test], pre.iloc[-n_test:]
    fit = garch_reg(return_type="log_return", distribution="t").fit(train, "price ~ date")

    # rolling one-step-ahead variance with parameters frozen at the training sample
    res = fit.fit_data["result"]
    from arch import arch_model

    ret = 100 * np.diff(np.log(pre["price"].to_numpy()))
    am = arch_model(ret, mean="Constant", vol="GARCH", p=1, q=1, dist="t", rescale=False)
    full = am.fix(res.params.values)
    var_h = np.asarray(full.conditional_volatility) ** 2
    k = len(train) - 1  # returns index of first test return
    h_t = var_h[k:]
    r_t = ret[k:] - res.params["mu"]
    const_var = float(np.var(ret[:k]))

    def qlike(v):
        v = np.broadcast_to(v, r_t.shape)
        return float(np.mean(np.log(v) + r_t**2 / v))

    assert qlike(h_t) < qlike(const_var)
    # 1% VaR breach rate of the GARCH-t forecast is near nominal (loose band)
    nu = res.params["nu"]
    from scipy import stats as sps

    z = sps.t.ppf(0.01, nu) * np.sqrt((nu - 2) / nu)
    breach = float(np.mean(r_t < z * np.sqrt(h_t)))
    assert 0.003 < breach < 0.04


def test_evaluate_reports_test_qlike(crude):
    pre = crude[crude["date"] < "2020-04-01"].reset_index(drop=True)
    train, test = pre.iloc[:-60], pre.iloc[-60:]
    fit = garch_reg(return_type="log_return").fit(train, "price ~ date")
    fit = fit.evaluate(test)
    outputs, _, stats = fit.extract_outputs()
    assert "test" in set(outputs["split"])
    assert ((stats["metric"] == "qlike") & (stats["split"] == "test")).any()


# --------------------------------------------------------------------------------------
# Gap 8 (W2-D): wider univariate garch_reg — vol models, distributions, exog mean, MA.
# --------------------------------------------------------------------------------------


def _future(df, h=5):
    return pd.DataFrame(
        {"date": pd.bdate_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=h)}
    )


@pytest.mark.parametrize(
    "kw",
    [
        dict(vol="garch"),
        dict(vol="gjr"),
        dict(vol="egarch"),
        dict(vol="aparch"),
        dict(vol="figarch"),
        dict(vol="harch", p=3),
    ],
    ids=lambda k: k["vol"],
)
def test_each_vol_model_fits_and_forecasts(kw):
    df = _simulate_garch(1200, seed=1)
    fit = garch_reg(**kw).fit(df, "r ~ date")
    outputs, coef, stats = fit.extract_outputs()
    assert (outputs["conditional_variance"].dropna() > 0).all()
    names = set(coef["variable"])
    if kw["vol"] == "gjr":
        assert "gamma[1]" in names
    if kw["vol"] == "aparch":
        assert "delta" in names
    if kw["vol"] == "figarch":
        assert "d" in names
    p = fit.predict(_future(df, 6), type="conf_int")
    assert list(p.columns) == [
        ".pred",
        ".pred_lower",
        ".pred_upper",
        ".pred_variance",
        ".pred_volatility",
    ]
    assert len(p) == 6
    assert np.isfinite(p.to_numpy()).all()
    assert (p[".pred_variance"] > 0).all()
    assert np.allclose(p[".pred_volatility"], np.sqrt(p[".pred_variance"]))
    assert (p[".pred_upper"] > p[".pred_lower"]).all()
    # long-run variance is ~1 for this DGP; forecasts must be on that scale
    assert 0.1 < float(p[".pred_variance"].mean()) < 10


def test_simulation_forecast_is_deterministic():
    df = _simulate_garch(1000, seed=2)
    fit = garch_reg(vol="egarch").fit(df, "r ~ date")
    a = fit.predict(_future(df, 4))
    b = fit.predict(_future(df, 4))
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("dist", ["skewt", "skewstudent", "ged"])
def test_new_distributions_fit_and_forecast(dist):
    df = _simulate_garch(1200, seed=3)
    fit = garch_reg(distribution=dist).fit(df, "r ~ date")
    _, coef, _ = fit.extract_outputs()
    names = set(coef["variable"])
    if dist in ("skewt", "skewstudent"):
        assert {"eta", "lambda"} <= names
    else:
        assert "nu" in names
    p = fit.predict(_future(df, 5), type="quantile", alpha=[0.05, 0.5, 0.95])
    assert np.isfinite(p.to_numpy()).all()
    assert (p[".pred_q95"] > p[".pred_q50"]).all() and (p[".pred_q50"] > p[".pred_q05"]).all()
    assert (p[".pred_variance"] > 0).all()


def test_spec_validation_new_args():
    with pytest.raises(ValueError, match="vol"):
        garch_reg(vol="stochastic")
    with pytest.raises(ValueError, match="figarch"):
        garch_reg(vol="figarch", p=2)
    with pytest.raises(ValueError, match="o"):
        garch_reg(vol="figarch", o=1)
    assert garch_reg(vol="gjr").args["o"] == 1
    assert garch_reg(distribution="skewstudent").args["distribution"] == "skewt"


def test_ma_order_validation():
    assert garch_reg(ma_order=0).args["ma_order"] == 0
    assert garch_reg(ma_order=1).args["ma_order"] == 1  # two-step ARMA-GARCH, fitted below
    with pytest.raises(ValueError, match="ma_order"):
        garch_reg(ma_order=-1)


def _simulate_arma_garch(
    seed, n=4000, mu=0.2, phi=0.5, theta=0.4, omega=0.1, alpha=0.1, beta=0.8, burn=500
):
    """ARMA(1,1)-GARCH(1,1) with normal errors; ``mu`` is the process mean."""
    rng = np.random.default_rng(seed)
    N = n + burn
    z = rng.standard_normal(N)
    h = np.empty(N)
    e = np.empty(N)
    y = np.empty(N)
    h[0] = omega / (1 - alpha - beta)
    e[0] = np.sqrt(h[0]) * z[0]
    y[0] = mu + e[0]
    for t in range(1, N):
        h[t] = omega + alpha * e[t - 1] ** 2 + beta * h[t - 1]
        e[t] = np.sqrt(h[t]) * z[t]
        y[t] = mu + phi * (y[t - 1] - mu) + e[t] + theta * e[t - 1]
    return pd.DataFrame({"date": pd.date_range("2010-01-01", periods=n, freq="D"), "r": y[burn:]})


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_two_step_arma_garch_recovers_known_parameters(seed):
    """Truth: Const 0.2, AR 0.5, MA 0.4, alpha 0.1, beta 0.8 (persistence 0.9), n=4000.

    Measured on seeds 0-3 when written: |AR err| <= 0.011, |MA err| <= 0.03,
    |Const err| <= 0.024, |alpha err| <= 0.014, |persistence err| <= 0.028.
    """
    d = _simulate_arma_garch(seed)
    fit = garch_reg(mean="ar", ar_lags=1, ma_order=1).fit(d, "r ~ date")
    outputs, coefs, stats = fit.extract_outputs()
    c = coefs.set_index("variable")["coefficient"]
    assert list(c.index) == ["Const", "y[1]", "ma[1]", "omega", "alpha[1]", "beta[1]"]
    assert abs(c["y[1]"] - 0.5) < 0.08
    assert abs(c["ma[1]"] - 0.4) < 0.08
    assert abs(c["Const"] - 0.2) < 0.08
    assert abs(c["alpha[1]"] - 0.1) < 0.05
    persistence = float(stats.loc[stats["metric"] == "persistence", "value"].iloc[0])
    assert abs(persistence - 0.9) < 0.06
    # honesty markers: two-step estimation, GARCH-stage criteria named as such
    metrics = set(stats["metric"])
    assert {"garch_stage_log_likelihood", "garch_stage_aic", "mean_stage_aic"} <= metrics
    assert "log_likelihood" not in metrics
    assert stats.loc[stats["metric"] == "estimation", "value"].iloc[0] == "two_step"
    # residuals are the ARMA innovations, and the MA term really whitens them
    train = outputs[outputs["split"] == "train"]
    resid = train["residuals"].to_numpy(dtype=float)
    acf1 = np.corrcoef(resid[1:], resid[:-1])[0, 1]
    assert abs(acf1) < 0.05


def test_two_step_arma_garch_forecast_matches_the_arma_recursion():
    d = _simulate_arma_garch(1)
    fit = garch_reg(mean="ar", ar_lags=1, ma_order=1).fit(d, "r ~ date")
    # steps 1..6 after the training end (rows are placed by date, review #428)
    start = pd.Timestamp(d["date"].iloc[-1]) + pd.Timedelta(days=1)
    new = pd.DataFrame({"date": pd.date_range(start, periods=6, freq="D")})
    pred = fit.predict(new)
    arma = fit.fit_data["mean_result"]
    # mean path is the statsmodels ARMA forecast (MA term only matters at step 1)
    np.testing.assert_allclose(pred[".pred"].to_numpy(), np.asarray(arma.forecast(6)), rtol=1e-9)
    # decays towards the process mean
    c = fit.extract_outputs()[1].set_index("variable")["coefficient"]
    assert abs(pred[".pred"].iloc[-1] - c["Const"]) < abs(pred[".pred"].iloc[0] - c["Const"])
    # variance reverts to the unconditional level omega / (1 - persistence)
    var = pred[".pred_variance"].to_numpy()
    assert np.all(np.isfinite(var)) and np.all(var > 0)
    ci = fit.predict(new, type="conf_int")
    assert (ci[".pred_lower"] < ci[".pred"]).all() and (ci[".pred"] < ci[".pred_upper"]).all()
    # forecast is deterministic
    pd.testing.assert_frame_equal(pred, fit.predict(new))


def test_two_step_pure_ma_and_zero_mean_variants():
    d = _simulate_arma_garch(2, phi=0.0, mu=0.0)
    const = garch_reg(mean="constant", ma_order=1).fit(d, "r ~ date")
    c = const.extract_outputs()[1].set_index("variable")["coefficient"]
    assert list(c.index)[:2] == ["Const", "ma[1]"] and abs(c["ma[1]"] - 0.4) < 0.1
    zero = garch_reg(mean="zero", ma_order=1).fit(d, "r ~ date")
    z = zero.extract_outputs()[1].set_index("variable")["coefficient"]
    assert "Const" not in z.index and abs(z["ma[1]"] - 0.4) < 0.1
    two = garch_reg(mean="zero", ma_order=2).fit(d, "r ~ date")
    assert {"ma[1]", "ma[2]"} <= set(two.extract_outputs()[1]["variable"])


def test_two_step_rescales_small_returns():
    """A tiny-variance series triggers the arch rescale; the mean must come back unscaled."""
    d = _simulate_arma_garch(0)
    small = d.assign(r=d["r"] * 1e-3)
    fit = garch_reg(mean="ar", ar_lags=1, ma_order=1).fit(small, "r ~ date")
    c = fit.extract_outputs()[1].set_index("variable")["coefficient"]
    assert fit.fit_data["scale"] != 1.0
    assert abs(c["Const"] - 0.2e-3) < 0.1e-3
    assert abs(c["ma[1]"] - 0.4) < 0.1


def test_two_step_arma_garch_rejects_exogenous_regressors():
    d = _simulate_arma_garch(0).assign(x=lambda t: np.arange(len(t)) % 7)
    with pytest.raises(NotImplementedError, match="exogenous"):
        garch_reg(ma_order=1).fit(d, "r ~ x + date")


def test_ma_order_unsupported_on_pymc_engine():
    pytest.importorskip("pymc")
    import py_bayes  # noqa: F401  registers the pymc garch engine

    d = _simulate_arma_garch(0, n=200)
    with pytest.raises(NotImplementedError, match="ma_order=0 only"):
        garch_reg(ma_order=1, engine="pymc").fit(d, "r ~ date")


def _simulate_garch_x(n=3000, beta_x=0.8, mu=0.2, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    h = 0.05 / (1 - 0.1 - 0.85)
    e = np.empty(n)
    for t in range(n):
        e[t] = np.sqrt(h) * rng.standard_normal()
        h = 0.05 + 0.1 * e[t] ** 2 + 0.85 * h
    return pd.DataFrame(
        {"date": pd.bdate_range("2000-01-03", periods=n), "r": mu + beta_x * x + e, "x": x}
    )


@pytest.mark.parametrize("mean", ["constant", "zero", "ar"])
def test_exogenous_coefficient_recovered(mean):
    df = _simulate_garch_x()
    if mean == "zero":
        df["r"] = df["r"] - 0.2
    fit = garch_reg(mean=mean).fit(df, "r ~ x + date")
    _, coef, _ = fit.extract_outputs()
    c = coef.set_index("variable")["coefficient"]
    assert c["x"] == pytest.approx(0.8, abs=0.05)
    if mean == "zero":
        assert "Const" not in c.index and "mu" not in c.index
    else:
        assert c["Const"] == pytest.approx(0.2, abs=0.07)
    if mean == "ar":
        assert abs(c["y[1]"]) < 0.06


def test_exogenous_coefficient_recovered_rescaled_units():
    """Small-scale returns trigger internal rescaling; reported coefs stay in data units."""
    df = _simulate_garch_x(seed=6)
    df["r"] = df["r"] * 0.01
    fit = garch_reg().fit(df, "r ~ x + date")
    c = fit.extract_outputs()[1].set_index("variable")["coefficient"]
    assert c["x"] == pytest.approx(0.008, abs=0.0005)
    assert c["Const"] == pytest.approx(0.002, abs=0.0007)


def test_exogenous_forecast_uses_future_x():
    df = _simulate_garch_x(2000, seed=7)
    fit = garch_reg().fit(df, "r ~ x + date")
    c = fit.extract_outputs()[1].set_index("variable")["coefficient"]
    fut = _future(df, 4)
    fut["x"] = [2.0, -1.0, 0.0, 3.0]
    p = fit.predict(fut)
    expected = c["Const"] + c["x"] * fut["x"].to_numpy()
    assert np.allclose(p[".pred"].to_numpy(), expected, atol=1e-8)
    assert (p[".pred_variance"] > 0).all()


def test_exogenous_forecast_missing_future_x_raises():
    df = _simulate_garch_x(800, seed=8)
    fit = garch_reg().fit(df, "r ~ x + date")
    with pytest.raises(ValueError, match="future values"):
        fit.predict(_future(df, 3))
    fut = _future(df, 3)
    fut["x"] = [1.0, np.nan, 0.0]
    with pytest.raises(ValueError, match="future values"):
        fit.predict(fut)


def test_exogenous_no_longer_ignored_warning():
    import warnings

    df = _simulate_garch_x(800, seed=9)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        fit = garch_reg().fit(df, "r ~ x + date")
    assert fit.fit_data["exog_vars"] == ["x"]


def test_default_output_snapshot_unchanged():
    """Default spec path must give the exact same coefficient table as the pre-W2-D engine.

    Values were captured from the unmodified engine (arch 8.0) before the widening.

    Tolerance: the estimates come from arch's SLSQP fit with scipy's default
    ``ftol=1e-6``, so they are only defined to optimizer precision. Running the
    snapshot's own commit (15926383) on NumPy 1.26.4 / SciPy 1.16.3 / OpenBLAS
    gives the same values as HEAD, but they differ from the captured snapshot by
    up to 2.3e-7 relative (coefficients) and 2.1e-7 relative / 8.2e-9 absolute
    (forecasts). ``rtol=1e-6`` matches the optimizer tolerance and still fails on
    any change to the default model path.
    """
    rtol = 1e-6
    df = _simulate_garch(1000, seed=11)
    fit = garch_reg().fit(df, "r ~ date")
    c = fit.extract_outputs()[1].set_index("variable")["coefficient"]
    assert list(c.index) == ["mu", "omega", "alpha[1]", "beta[1]"]
    snap = [0.019660263494078168, 0.04660233244503781, 0.11825365279307425, 0.8383803655910361]
    np.testing.assert_allclose(c.to_numpy(), snap, rtol=rtol)
    # The snapshot band was captured when conf_int hard-coded the 5%/95% quantiles (a
    # 90% interval); conf_int now honours alpha (default 0.05 -> 95%), so alpha=0.10
    # must reproduce the captured values exactly.
    p = fit.predict(_future(df, 3), type="conf_int", alpha=0.10)
    p95 = fit.predict(_future(df, 3), type="conf_int")
    np.testing.assert_allclose(
        (p95[".pred_upper"] - p95[".pred"]) / p95[".pred_volatility"], 1.959963984540054
    )
    assert list(p.columns) == [
        ".pred",
        ".pred_lower",
        ".pred_upper",
        ".pred_variance",
        ".pred_volatility",
    ]
    np.testing.assert_allclose(p[".pred"], [0.0196602635] * 3, rtol=rtol)
    np.testing.assert_allclose(
        p[".pred_lower"], [-1.6326598461, -1.6349847848, -1.6372058471], rtol=rtol
    )
    np.testing.assert_allclose(
        p[".pred_upper"], [1.671980373, 1.6743053118, 1.6765263741], rtol=rtol
    )
    np.testing.assert_allclose(
        p[".pred_variance"], [1.0090992035, 1.0119409584, 1.0146594778], rtol=rtol
    )
    np.testing.assert_allclose(
        p[".pred_volatility"], [1.0045392991, 1.0059527615, 1.0073030715], rtol=rtol
    )


def test_figarch_accepts_zero_arch_order():
    """FIGARCH(0,d,q) is a standard spec; p=0 must construct and fit."""
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {"date": pd.date_range("2020-01-01", periods=400), "y": rng.standard_t(5, 400)}
    )
    fit = garch_reg(vol="figarch", p=0, q=1).fit(df, "y ~ date")
    assert fit.spec.args["p"] == 0


def test_non_figarch_still_requires_positive_p():
    with pytest.raises(ValueError, match="p must be >= 1"):
        garch_reg(vol="garch", p=0)
