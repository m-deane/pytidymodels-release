"""markov_switch_reg and unobs_comp_reg on statsmodels (L-13)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from py_parsnip import markov_switch_reg, unobs_comp_reg

DATA = (
    Path(__file__).resolve().parents[2]
    / "_md"
    / "__data"
    / "all_commodities_futures_collection.csv"
)


def _regime_series(n=600, seed=1):
    """Known-answer data: 2-state Markov chain, regime means 0 and 3, sd 0.5."""
    rng = np.random.default_rng(seed)
    P = np.array([[0.95, 0.05], [0.10, 0.90]])  # row = from
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = rng.choice(2, p=P[s[t - 1]])
    y = np.where(s == 1, 3.0, 0.0) + 0.5 * rng.standard_normal(n)
    return pd.DataFrame({"date": pd.date_range("2010-01-01", periods=n, freq="D"), "y": y}), s


@pytest.fixture(scope="module")
def crude_weekly():
    if not DATA.is_file():
        pytest.skip("gitignored commodities series is not in this checkout")
    d = pd.read_csv(DATA, parse_dates=["date"])
    d = d[d["commodity"].str.contains("Crude")]
    d = d[d["ticker"] == d["ticker"].iloc[0]].sort_values("date")
    w = d.set_index("date")["close"].resample("W").last().dropna()
    w = w[w.index < "2020-03-01"]
    return pd.DataFrame({"date": w.index, "price": w.values})


# ------------------------------------------------------------------ markov_switch_reg
def test_ms_spec_validation():
    with pytest.raises(ValueError):
        markov_switch_reg(k_regimes=1)
    assert markov_switch_reg(k_regimes=3).args["k_regimes"] == 3


def test_ms_known_answer_regime_means_and_probabilities():
    df, s = _regime_series()
    fit = markov_switch_reg(k_regimes=2).fit(df, "y ~ date")
    outputs, coef, stats = fit.extract_outputs()
    c = coef.set_index("variable")["coefficient"]
    means = sorted([c["const[0]"], c["const[1]"]])
    assert means[0] == pytest.approx(0.0, abs=0.2)
    assert means[1] == pytest.approx(3.0, abs=0.2)
    assert {"prob_regime_0", "prob_regime_1", "regime"} <= set(outputs)
    probs = outputs[["prob_regime_0", "prob_regime_1"]].sum(axis=1)
    assert np.allclose(probs, 1.0)
    # regime label agrees with the simulated chain up to label switching
    est = outputs["regime"].to_numpy().astype(int)
    agree = max(np.mean(est == s), np.mean(est == 1 - s))
    assert agree > 0.95
    assert {"log_likelihood", "aic", "bic", "expected_duration_regime_0"} <= set(stats["metric"])


def test_ms_forecast_mixture_and_intervals():
    df, _ = _regime_series()
    fit = markov_switch_reg().fit(df, "y ~ date")
    fut = pd.DataFrame(
        {"date": pd.date_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=6)}
    )
    p = fit.predict(fut, type="conf_int")
    assert len(p) == 6
    assert ((p[".pred_lower"] < p[".pred"]) & (p[".pred"] < p[".pred_upper"])).all()
    pr = p[[c for c in p.columns if c.startswith(".pred_prob_regime")]].sum(axis=1)
    assert np.allclose(pr, 1.0)


def test_ms_with_predictor_recovers_slope():
    rng = np.random.default_rng(3)
    n = 500
    x = rng.standard_normal(n)
    df = pd.DataFrame({"date": pd.date_range("2012-01-01", periods=n), "x": x})
    s = (np.arange(n) // 100) % 2
    df["y"] = np.where(s == 1, 2.0, -2.0) + 1.5 * x + 0.3 * rng.standard_normal(n)
    fit = markov_switch_reg(switching_exog=False, switching_variance=False).fit(df, "y ~ x + date")
    c = fit.extract_outputs()[1].set_index("variable")["coefficient"]
    assert next(v for k, v in c.items() if k.startswith("x")) == pytest.approx(1.5, abs=0.15)


def test_ms_real_crude_two_variance_regimes(crude_weekly):
    ret = pd.DataFrame(
        {
            "date": crude_weekly["date"].iloc[1:].values,
            "r": 100 * np.diff(np.log(crude_weekly["price"].to_numpy())),
        }
    )
    fit = markov_switch_reg(k_regimes=2).fit(ret, "r ~ date")
    _, coef, stats = fit.extract_outputs()
    v = coef.set_index("variable")["coefficient"]
    s2 = sorted([v["sigma2[0]"], v["sigma2[1]"]])
    assert s2[1] / s2[0] > 1.5  # calm vs turbulent regimes
    dur = stats.set_index("metric")["value"]
    assert float(dur["expected_duration_regime_0"]) > 1.0


def test_ms_autoregression_fits_but_oos_forecast_documented():
    df, _ = _regime_series(400)
    fit = markov_switch_reg(order=1).fit(df, "y ~ date")
    outputs, _, _ = fit.extract_outputs()
    assert outputs["prob_regime_0"].notna().sum() == len(df) - 1
    fut = pd.DataFrame(
        {"date": pd.date_range(df["date"].iloc[-1] + pd.Timedelta(days=1), periods=3)}
    )
    with pytest.raises(NotImplementedError):
        fit.predict(fut)


# ------------------------------------------------------------------- unobs_comp_reg
def test_uc_spec_validation():
    with pytest.raises(ValueError):
        unobs_comp_reg(level="nonsense")
    with pytest.raises(ValueError):
        unobs_comp_reg(seasonal_period=1)


def test_uc_known_answer_local_level_variances():
    rng = np.random.default_rng(5)
    n = 800
    lvl = np.cumsum(rng.normal(0, 1.0, n))  # sigma_level = 1
    y = lvl + rng.normal(0, 2.0, n)  # sigma_irregular = 2
    df = pd.DataFrame({"date": pd.date_range("2005-01-01", periods=n), "y": y})
    fit = unobs_comp_reg(level="local level").fit(df, "y ~ date")
    outputs, coef, stats = fit.extract_outputs()
    c = coef.set_index("variable")["coefficient"]
    assert c["sigma2.irregular"] == pytest.approx(4.0, rel=0.35)
    assert c["sigma2.level"] == pytest.approx(1.0, rel=0.35)
    assert "level" in outputs.columns
    assert {"log_likelihood", "aic", "bic"} <= set(stats["metric"])


def test_uc_trend_seasonal_and_regression_forecast():
    rng = np.random.default_rng(7)
    n = 240
    t = np.arange(n)
    x = rng.standard_normal(n + 12)
    season = np.tile(np.sin(2 * np.pi * np.arange(12) / 12), n // 12 + 2)
    y_all = (
        0.05 * np.arange(n + 12)
        + 2 * season[: n + 12]
        + 1.0 * x
        + 0.2 * rng.standard_normal(n + 12)
    )
    dates = pd.date_range("2000-01-31", periods=n + 12, freq="ME")
    full = pd.DataFrame({"date": dates, "x": x, "y": y_all})
    tr, te = full.iloc[:n], full.iloc[n:]
    fit = unobs_comp_reg(level="local linear trend", seasonal_period=12).fit(tr, "y ~ x + date")
    outputs, coef, _ = fit.extract_outputs()
    assert {"level", "trend", "seasonal"} <= set(outputs.columns)
    assert coef.set_index("variable")["coefficient"]["beta.x"] == pytest.approx(1.0, abs=0.15)
    p = fit.predict(te, type="conf_int")
    rmse = float(np.sqrt(np.mean((p[".pred"].to_numpy() - te["y"].to_numpy()) ** 2)))
    assert rmse < 1.0
    assert (p[".pred_upper"] > p[".pred_lower"]).all()


def test_uc_real_crude_weekly_local_linear_trend(crude_weekly):
    train, test = crude_weekly.iloc[:-26], crude_weekly.iloc[-26:]
    fit = unobs_comp_reg(level="local linear trend").fit(train, "price ~ date")
    p = fit.predict(test, type="conf_int")
    assert len(p) == 26 and p[".pred"].notna().all()
    width = (p[".pred_upper"] - p[".pred_lower"]).to_numpy()
    assert width[-1] > width[0]  # uncertainty grows with horizon
    fit = fit.evaluate(test)
    _, _, stats = fit.extract_outputs()
    assert ((stats["metric"] == "rmse") & (stats["split"] == "test")).any()


def test_ms_forecast_uses_predictor_values():
    rng = np.random.default_rng(11)
    n = 400
    x = rng.standard_normal(n + 5)
    s = (np.arange(n + 5) // 100) % 2
    y = np.where(s == 1, 2.0, -2.0) + 1.5 * x + 0.3 * rng.standard_normal(n + 5)
    full = pd.DataFrame({"date": pd.date_range("2012-01-01", periods=n + 5), "x": x, "y": y})
    fit = markov_switch_reg(switching_exog=False, switching_variance=False).fit(
        full.iloc[:n], "y ~ x + date"
    )
    hi, lo = full.iloc[n:].copy(), full.iloc[n:].copy()
    hi["x"], lo["x"] = 3.0, -3.0
    assert (fit.predict(hi)[".pred"].to_numpy() > fit.predict(lo)[".pred"].to_numpy()).all()
