#!/usr/bin/env python3
"""Regenerate the figures for Chapters 79-83.

    python textbook/scripts/generate_ch79_ch83_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Every figure is drawn from real
py-tidymodels calls on each chapter's own seeded, synthetic data; nothing is typed
in by hand. matplotlib (Agg) at 150 dpi; fixed seeds. Where the library returns a
plotly figure (Chapter 79 ``plot_influence``) the plot is redrawn in matplotlib from
the figure's own trace data. Numbers are printed to stdout by section so the
chapters' output blocks can be checked against a run.
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from textbook.ddods_styling_guide.graphics import ayu_dark  # noqa: E402

ayu_dark.apply()  # DDODS ayu night-owl theme

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150
GREY, GREEN, ORANGE, BLUE, RED = "#7a7a7a", "#0b7a5a", "#d9822b", "#2f6fb0", "#b5412f"


def _section(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


def _save(fig, out: Path, name: str) -> Path:
    path = out / name
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print("wrote", path.name, flush=True)
    return path


# =========================================================================== ch79
def build_ch79(out: Path) -> list[Path]:
    from py_parsnip import linear_reg, rand_forest
    from py_workflows import workflow
    from py_yardstick.curves import (ecdf_residuals, gain_curve, halfnormal, pr_curve,
                                     rec_curve, rroc_curve)
    from py_visualize import plot_influence

    rng = np.random.default_rng(7931)
    n = 240
    month = pd.date_range("2005-01-01", periods=n, freq="MS")
    winter = np.cos(2 * np.pi * (month.month - 1) / 12)
    hdd = 450 + 400 * winter + rng.normal(0, 60, n)
    storage_gap = 150 * np.sin(np.arange(n) / 19.0) + rng.normal(0, 70, n)
    lng = 2.0 + 0.05 * np.arange(n) / 12 + rng.normal(0, 0.25, n)
    oil = 70 + 15 * np.sin(np.arange(n) / 31.0) + rng.normal(0, 6, n)
    cold_tight = (np.clip(hdd - 700, 0, None) * np.clip(-storage_gap - 40, 0, None)) / 4500
    hh = (3.0 + 0.0022 * (hdd - 450) - 0.0042 * storage_gap + 0.35 * lng + 0.012 * (oil - 70)
          + 1.0 * cold_tight + rng.normal(0, 0.55, n))
    gas = pd.DataFrame({"month": month, "hh": np.clip(hh, 1.2, None), "hdd": hdd,
                        "storage_gap": storage_gap, "lng": lng, "oil": oil})
    train, test = gas.iloc[:150].copy(), gas.iloc[150:].copy()
    formula = "hh ~ hdd + storage_gap + lng + oil"
    lin = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
    forest = (workflow().add_formula(formula)
              .add_model(rand_forest(trees=300, min_n=5).set_mode("regression")).fit(train))
    y = test["hh"].to_numpy()
    pred = {"linear": lin.predict(test)[".pred"].to_numpy(),
            "forest": forest.predict(test)[".pred"].to_numpy()}
    col = {"linear": BLUE, "forest": GREEN}
    paths = []

    # --- Figure 1: REC and RROC
    _section("ch79 rec/rroc")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, p in pred.items():
        c = rec_curve(y, p)
        ax[0].step(c["tolerance"], c["accuracy"], where="post", color=col[k],
                   label=f"{k} (area over curve {c.attrs['aoc']:.3f})")
        r = rroc_curve(y, p)
        ax[1].plot(r["over"], r["under"], color=col[k], label=k)
        ax[1].scatter(r.attrs["over"], r.attrs["under"], color=col[k], zorder=3, s=40,
                      edgecolor="black")
        print(k, "shift 0 over/under", round(r.attrs["over"], 1), round(r.attrs["under"], 1))
    for tol in (0.5, 1.0):
        ax[0].axvline(tol, color=GREY, ls=":", lw=1)
    ax[0].set_xlim(0, 3); ax[0].set_ylim(0, 1.02)
    ax[0].set_xlabel("tolerance ($/MMBtu)"); ax[0].set_ylabel("share of held-out months within tolerance")
    ax[0].set_title("REC: how often is the miss small enough"); ax[0].legend(loc="lower right")
    ax[1].set_xlabel("OVER: total over-estimate after shift ($/MMBtu)")
    ax[1].set_ylabel("UNDER: total under-estimate after shift ($/MMBtu)")
    ax[1].set_title("RROC: which way does it miss (dot = shift 0)"); ax[1].legend(loc="lower right")
    paths.append(_save(fig, out, "ch79_rec_rroc.png"))

    # --- Figure 2: half-normal and residual ECDF
    _section("ch79 residual checks")
    h = halfnormal(lin, n_sim=199, seed=1)
    resid = y - pred["linear"]
    e = ecdf_residuals(resid)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    inside = h["inside"].to_numpy()
    ax[0].fill_between(h["theoretical"], h["lower"], h["upper"], color=GREY, alpha=0.25,
                       label="95% simulated envelope")
    ax[0].plot(h["theoretical"], h["median"], color=GREY, lw=1)
    ax[0].scatter(h["theoretical"][inside], h["residual"][inside], s=14, color=BLUE, label="inside")
    ax[0].scatter(h["theoretical"][~inside], h["residual"][~inside], s=18, color=RED, label="outside")
    ax[0].set_xlabel("half-normal quantile"); ax[0].set_ylabel("|studentized residual|")
    ax[0].set_title(f"Half-normal, linear fit (coverage {h.attrs['coverage']:.1%})")
    ax[0].legend(loc="upper left")
    print("halfnormal coverage", round(h.attrs["coverage"], 3))
    for sign, colr in (("negative", ORANGE), ("positive", BLUE)):
        s = e[e["sign"] == sign]
        ax[1].step(s["residual"].abs(), s["ecdf"], where="post", color=colr,
                   label=f"{sign} residuals (n={len(s)})")
    ax[1].set_xlabel("residual magnitude ($/MMBtu)"); ax[1].set_ylabel("share of that sign")
    ax[1].set_title("Two-sided residual ECDF, linear fit"); ax[1].legend(loc="lower right")
    print(e.groupby("sign")["residual"].agg(["count", "min", "max"]).round(2))
    paths.append(_save(fig, out, "ch79_residual_checks.png"))

    # --- Figure 3: PR and gain
    _section("ch79 ranking")
    cut = float(train["hh"].quantile(0.9))
    spike = (y > cut).astype(int)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for k, p in pred.items():
        c = pr_curve(spike, p)
        ax[0].plot(c["recall"], c["precision"], color=col[k], label=f"{k} (AP {c.attrs['auprc']:.3f})")
        g = gain_curve(spike, p, n_bins=10)
        ax[1].plot(g["percent_tested"], g["percent_found"], marker="o", ms=4, color=col[k], label=k)
        print(k, "AP", round(c.attrs["auprc"], 3),
              "top20 found", float(g.loc[g.percent_tested == 20, "percent_found"].iloc[0]))
    ax[0].axhline(spike.mean(), color=GREY, ls="--", label=f"prevalence {spike.mean():.3f}")
    ax[0].set_xlabel("recall (share of spike months found)"); ax[0].set_ylabel("precision")
    ax[0].set_ylim(0, 1.05); ax[0].set_title("Precision-recall for spike months")
    ax[0].legend(loc="lower left")
    ax[1].plot([0, 100], [0, 100], color=GREY, ls="--", label="random ranking")
    ax[1].set_xlabel("% of months tested (ranked by predicted price)")
    ax[1].set_ylabel("% of spike months found"); ax[1].set_title("Cumulative gain")
    ax[1].legend(loc="lower right")
    paths.append(_save(fig, out, "ch79_spike_ranking.png"))

    # --- Figure 4: influence plot redrawn from plot_influence trace data
    _section("ch79 influence")
    fig_p = plot_influence(lin)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for t, colr in zip(fig_p.data, (BLUE, RED)):
        size = np.asarray(t.marker.size, dtype=float)
        ax.scatter(t.x, t.y, s=size * 3, color=colr, alpha=0.55, edgecolor="white", lw=0.5,
                   label=f"{t.name} ({len(t.x)})")
    for yv in (-3, 3):
        ax.axhline(yv, color=GREY, ls="--", lw=1)
    ax.set_xlabel("hat value (leverage)"); ax.set_ylabel("studentized residual")
    ax.set_title("Influence plot, linear fit (bubble area ~ Cook's distance)")
    ax.legend(loc="lower right", fontsize=8)
    print([len(t.x) for t in fig_p.data])
    paths.append(_save(fig, out, "ch79_influence.png"))
    return paths


# =========================================================================== ch80
def build_ch80(out: Path) -> list[Path]:
    from arch import arch_model
    from scipy.special import gammaln

    from py_parsnip import arfima_reg, arima_reg, garch_multivariate_reg, garch_reg

    rng = np.random.default_rng(80)
    n = 1250
    day = pd.bdate_range("2020-01-06", periods=n)
    omega, alpha, beta = np.array([0.04, 0.06]), np.array([0.07, 0.09]), np.array([0.91, 0.89])
    rho = np.where(np.arange(n) < 700, 0.55, 0.90)
    rho = pd.Series(rho).rolling(60, min_periods=1, center=True).mean().to_numpy()
    e1, e2 = rng.standard_normal(n), rng.standard_normal(n)
    var_t = omega / (1 - alpha - beta)
    ret = np.zeros((n, 2))
    for t in range(n):
        z = np.array([e1[t], rho[t] * e1[t] + np.sqrt(1 - rho[t] ** 2) * e2[t]])
        ret[t] = np.sqrt(var_t) * z
        var_t = omega + alpha * ret[t] ** 2 + beta * var_t
    rets = pd.DataFrame({"date": day, "brent": ret[:, 0], "wti": ret[:, 1]})
    train, test = rets.iloc[:1000].copy(), rets.iloc[1000:].copy()
    paths = []

    # --- Figure 1: variance forecast reverts; one-day-ahead tracks
    _section("ch80 garch")
    g = garch_reg(p=1, q=1).fit(train, "brent ~ date")
    _, coefs, stats = g.extract_outputs()
    s = stats.set_index("metric")["value"]
    pers = float(s["persistence"])
    om = float(coefs.set_index("variable").loc["omega", "coefficient"])
    lr_vol = float(np.sqrt(om / (1 - pers)))
    horizon = pd.DataFrame({"date": pd.bdate_range(train["date"].iloc[-1] + pd.offsets.BDay(1), periods=250)})
    fc = g.predict(horizon, type="numeric")
    all_ret = rets["brent"].to_numpy()
    frozen = arch_model(all_ret, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False)
    frozen = frozen.fix(g.fit_data["result"].params.values)
    vol_1d = np.sqrt(np.asarray(frozen.conditional_volatility) ** 2)[1000:]
    print("persistence", round(pers, 4), "long-run vol", round(lr_vol, 3),
          "fc vol day 1/20/60/250", fc[".pred_volatility"].iloc[[0, 19, 59, 249]].round(3).tolist())
    fig, ax = plt.subplots(figsize=(8, 4))
    k = np.arange(1, 251)
    ax.plot(k, vol_1d, color=GREY, lw=0.8, alpha=0.8, label="one-day-ahead volatility (parameters frozen)")
    ax.plot(k, fc[".pred_volatility"].to_numpy(), color=GREEN, lw=2.2, label="250-day forecast from the end of training")
    ax.axhline(lr_vol, color=ORANGE, ls="--", label=f"long-run volatility {lr_vol:.2f}")
    ax.set_xlabel("days after the end of training"); ax.set_ylabel("Brent daily volatility (% per day)")
    ax.set_title("GARCH forecast reverts to the long-run level; the one-day-ahead path keeps moving")
    ax.title.set_fontsize(10); ax.legend(loc="upper right", fontsize=8)
    paths.append(_save(fig, out, "ch80_variance_forecast.png"))

    # --- Figure 2: DCC vs CCC correlation, fitted and forecast, plus hedge ratio
    _section("ch80 dcc")
    dcc = garch_multivariate_reg(type="dcc").fit(train, "brent + wti ~ date")
    ccc = garch_multivariate_reg(type="ccc").fit(train, "brent + wti ~ date")
    cond = dcc.fit_data["cond_corr"][:, 0, 1]
    ccc_level = float(ccc.fit_data["cond_corr"][0, 0, 1])
    ahead = test[["date"]].iloc[:60]
    cor = dcc.predict(ahead, type="correlation")
    real60 = float(test["brent"].iloc[:60].corr(test["wti"].iloc[:60]))
    def hedge(cov_table):
        w = cov_table.pivot(index=".step", columns=["series_1", "series_2"], values=".pred_covariance")
        return w[("brent", "wti")] / w[("wti", "wti")]
    h_dcc = hedge(dcc.predict(ahead, type="covariance"))
    h_ccc = hedge(ccc.predict(ahead, type="covariance"))
    f60 = test.iloc[:60]
    real_beta = float(np.cov(f60["brent"], f60["wti"])[0, 1] / f60["wti"].var())
    print("dcc corr step 1/60", cor[".pred_correlation"].iloc[[0, 59]].round(3).tolist(),
          "ccc", round(ccc_level, 3), "realised", round(real60, 3))
    print("hedge step 1/60 dcc", h_dcc.iloc[[0, 59]].round(3).tolist(), "ccc", h_ccc.iloc[[0, 59]].round(3).tolist(),
          "realised", round(real_beta, 3))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(train["date"], rho[:1000], color=GREY, lw=1.5, label="true correlation")
    ax[0].plot(train["date"], cond, color=GREEN, label="DCC fitted")
    ax[0].axhline(ccc_level, color=ORANGE, ls="--", label=f"CCC fitted ({ccc_level:.2f})")
    ax[0].set_ylabel("Brent/WTI correlation"); ax[0].set_xlabel("training date")
    ax[0].set_title("Fitted correlation path"); ax[0].legend(loc="lower right", fontsize=8)
    ax[0].tick_params(axis="x", labelrotation=30)
    st = cor[".step"].to_numpy()
    ax[1].plot(st, cor[".pred_correlation"], color=GREEN, label="DCC forecast")
    ax[1].axhline(ccc_level, color=ORANGE, ls="--", label="CCC forecast")
    ax[1].axhline(real60, color="black", ls=":", label=f"realised, 60 days ({real60:.2f})")
    ax[1].set_ylim(0.5, 1.0); ax[1].set_xlabel("days ahead"); ax[1].set_ylabel("Brent/WTI correlation")
    ax[1].set_title("Correlation forecast"); ax[1].legend(loc="lower right", fontsize=8)
    ax[2].plot(h_dcc.index, h_dcc.to_numpy(), color=GREEN, label="DCC hedge ratio")
    ax[2].plot(h_ccc.index, h_ccc.to_numpy(), color=ORANGE, label="CCC hedge ratio")
    ax[2].axhline(real_beta, color="black", ls=":", label=f"realised beta ({real_beta:.2f})")
    ax[2].set_ylim(0.5, 1.1); ax[2].set_xlabel("days ahead"); ax[2].set_ylabel("WTI futures per unit of Brent")
    ax[2].set_title("Minimum-variance hedge ratio"); ax[2].legend(loc="lower right", fontsize=8)
    paths.append(_save(fig, out, "ch80_dcc_correlation.png"))

    # --- Figure 3: ARFIMA vs ARMA autocorrelation
    _section("ch80 arfima")
    rng = np.random.default_rng(81)
    m, d_true = 1000, 0.35
    kk = np.arange(1, 3 * m)
    psi = np.concatenate([[1.0], np.cumprod((kk - 1 + d_true) / kk)])
    eps = rng.standard_normal(len(psi) + m)
    x = np.convolve(eps, psi, mode="full")[len(psi): len(psi) + m]
    spread = pd.DataFrame({"date": pd.bdate_range("2021-01-04", periods=m), "spread": 2.0 + 0.8 * x})
    sp_train = spread.iloc[:800]
    af = arfima_reg().fit(sp_train, "spread ~ date")
    arma = arima_reg(non_seasonal_ar=1, non_seasonal_ma=1).fit(sp_train, "spread ~ date")
    ac = arma.extract_outputs()[1].set_index("variable")["coefficient"]
    phi, theta = float(ac["ar.L1"]), float(ac["ma.L1"])
    d_hat = float(af.fit_data["d"])
    lags = np.arange(1, 101)
    def acf_arfima(k, d):
        return np.exp(gammaln(k + d) + gammaln(1 - d) - gammaln(k - d + 1) - gammaln(d))
    def acf_arma11(k, phi, theta):
        rho1 = (1 + phi * theta) * (phi + theta) / (1 + 2 * phi * theta + theta ** 2)
        return rho1 * phi ** (k - 1)
    xs = sp_train["spread"].to_numpy() - sp_train["spread"].mean()
    sample = np.array([np.sum(xs[:-k] * xs[k:]) / np.sum(xs * xs) for k in lags])
    print("d_hat", round(d_hat, 3), "phi/theta", round(phi, 3), round(theta, 3),
          "lag100 arfima/arma/true", round(float(acf_arfima(100, d_hat)), 3),
          round(float(acf_arma11(100, phi, theta)), 3), round(float(acf_arfima(100, d_true)), 3))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(lags, sample, color=GREY, lw=1, alpha=0.8, label="sample ACF of the 800 training days")
    ax.plot(lags, acf_arfima(lags, d_hat), color=GREEN, lw=2, label=f"ARFIMA implied (d = {d_hat:.3f})")
    ax.plot(lags, acf_arma11(lags, phi, theta), color=ORANGE, lw=2, label="ARMA(1,1) implied")
    ax.plot(lags, acf_arfima(lags, d_true), color="black", ls=":", label="true process (d = 0.35)")
    ax.axhline(0, color=GREY, lw=0.6)
    ax.set_xlabel("lag (business days)"); ax.set_ylabel("autocorrelation of the spread")
    ax.set_title("Long memory: ARFIMA keeps a tail that ARMA(1,1) loses by lag 20")
    ax.title.set_fontsize(10); ax.legend(loc="upper right", fontsize=8)
    paths.append(_save(fig, out, "ch80_arfima_acf.png"))

    # --- Figure 4: two-step ARMA-GARCH (new section)
    _section("ch80 arma-garch")
    d2, t2 = arma_garch_data()
    train2 = d2.iloc[:1200]
    fits = {ma: garch_reg(ma_order=ma).fit(train2, "ret ~ date") for ma in (0, 1)}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    nlag = 12
    for ma, colr, off in ((0, ORANGE, -0.15), (1, GREEN, 0.15)):
        o = fits[ma].extract_outputs()[0]
        res = o.loc[o["split"] == "train", "residuals"].to_numpy()
        res = res - res.mean()
        a = np.array([np.sum(res[:-k] * res[k:]) / np.sum(res * res) for k in range(1, nlag + 1)])
        ax[0].bar(np.arange(1, nlag + 1) + off, a, width=0.3, color=colr,
                  label="ma_order=0 (constant mean)" if ma == 0 else "ma_order=1 (two-step ARMA-GARCH)")
        print("ma", ma, "resid acf lag1", round(float(a[0]), 3))
    band = 1.96 / np.sqrt(1200)
    ax[0].axhline(band, color=GREY, ls="--", lw=1); ax[0].axhline(-band, color=GREY, ls="--", lw=1)
    ax[0].set_xlabel("lag (days)"); ax[0].set_ylabel("autocorrelation of mean residuals")
    ax[0].set_title("Residual autocorrelation (dashed = 95% band)"); ax[0].legend(fontsize=8)
    for ma, colr in ((0, ORANGE), (1, GREEN)):
        o = fits[ma].extract_outputs()[0]
        o = o[o["split"] == "train"].iloc[-250:]
        ax[1].plot(o["date"], o["conditional_volatility"], color=colr, lw=1.2, label=f"ma_order={ma}")
    ax[1].set_xlabel("date"); ax[1].set_ylabel("conditional volatility (% per day)")
    ax[1].set_title("Last 250 training days: fitted volatility"); ax[1].legend(fontsize=8)
    ax[1].tick_params(axis="x", labelrotation=30)
    paths.append(_save(fig, out, "ch80_arma_garch.png"))
    return paths


def arma_garch_data():
    """MA(1) returns with GARCH(1,1) shocks (seeded); shared with the chapter text."""
    rng = np.random.default_rng(82)
    n, theta, omega, alpha, beta = 1500, 0.5, 0.05, 0.08, 0.90
    h = omega / (1 - alpha - beta)
    e = np.zeros(n)
    for t in range(n):
        e[t] = np.sqrt(h) * rng.standard_normal()
        h = omega + alpha * e[t] ** 2 + beta * h
    r = 0.05 + e + theta * np.r_[0, e[:-1]]
    return pd.DataFrame({"date": pd.bdate_range("2019-01-01", periods=n), "ret": r}), theta


# =========================================================================== ch81
def rule_data():
    """The two seeded datasets of Chapter 81."""
    rng = np.random.default_rng(8101)
    n = 300
    refinery = pd.DataFrame({
        "crude": rng.normal(78, 9, n).round(2), "crack": rng.normal(24, 6, n).round(2),
        "util": rng.uniform(78, 97, n).round(1), "stocks": rng.normal(420, 25, n).round(1),
        "outage": rng.binomial(1, 0.15, n)})
    low = refinery["util"] < 88
    margin = np.where(low, 4.0 + 0.30 * refinery["crack"] - 0.02 * (refinery["crude"] - 78),
                      7.0 + 0.55 * refinery["crack"] - 0.01 * (refinery["crude"] - 78))
    refinery["margin"] = (margin - 3.5 * refinery["outage"] + rng.normal(0, 1.2, n)).round(3)
    rng = np.random.default_rng(8102)
    m = 500
    curve = pd.DataFrame({
        "spread": rng.normal(-0.4, 0.9, m).round(2), "stocks_dev": rng.normal(0, 18, m).round(1),
        "vol": rng.gamma(4, 1.8, m).round(2), "winter": rng.binomial(1, 0.33, m),
        "roll_days": rng.integers(1, 22, m)})
    z = (-1.1 * curve["spread"] + 0.07 * curve["stocks_dev"] - 0.5 * curve["winter"]
         + 0.02 * curve["vol"] + rng.normal(0, 0.9, m))
    curve.insert(0, "contango_next", np.where(z > 0.3, "yes", "no"))
    return refinery, curve


def build_ch81(out: Path) -> list[Path]:
    from py_interpret import active_predictors, extract_rules
    from py_parsnip import C5_rules, cubist_rules

    refinery, curve = rule_data()
    r_train, r_test = refinery.iloc[:240], refinery.iloc[240:]
    c_train, c_test = curve.iloc[:400], curve.iloc[400:]
    RF = "margin ~ crude + crack + util + stocks + outage"
    CF = "contango_next ~ spread + stocks_dev + vol + winter + roll_days"
    paths = []

    # --- Figure 1: the two Cubist rules
    _section("ch81 cubist")
    fit_c = cubist_rules(committees=1).fit(r_train, RF)
    rules_c = extract_rules(fit_c)
    print(rules_c[["rule_id", "rule", "n"]].to_string(index=False))
    cut = float(re.search(r"util <= ([0-9.]+)", rules_c["rule"].iloc[0]).group(1))
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    lo = r_train["util"] <= cut
    ax[0].scatter(r_train["util"][lo], r_train["margin"][lo], s=12, color=ORANGE, label="rule 1 rows")
    ax[0].scatter(r_train["util"][~lo], r_train["margin"][~lo], s=12, color=BLUE, label="rule 2 rows")
    ax[0].axvline(cut, color="black", ls="--", label=f"fitted break {cut}")
    ax[0].axvline(88, color=GREY, ls=":", label="true break 88")
    ax[0].set_xlabel("refinery utilisation (%)"); ax[0].set_ylabel("refinery margin ($/bbl)")
    ax[0].set_title("Training rows split by the rule condition"); ax[0].legend(fontsize=8, loc="upper left")
    xs = np.linspace(r_train["crack"].min(), r_train["crack"].max(), 50)
    means = r_train[["crude", "util", "stocks"]].mean()
    for (_, row), colr, mask in zip(fit_c.fit_data["rules"].iterrows(), (ORANGE, BLUE), (lo, ~lo)):
        t = row["terms"]
        base = t.get("(Intercept)", 0.0) + sum(v * means[k] for k, v in t.items() if k in means)
        ax[1].scatter(r_train["crack"][mask & (r_train["outage"] == 0)],
                      r_train["margin"][mask & (r_train["outage"] == 0)], s=10, color=colr, alpha=0.5)
        ax[1].plot(xs, base + t.get("crack", 0.0) * xs, color=colr, lw=2.2,
                   label=f"rule {int(row['rule_id'])}: slope {t.get('crack', 0.0):.3f}")
    ax[1].set_xlabel("3-2-1 crack ($/bbl)"); ax[1].set_ylabel("refinery margin ($/bbl)")
    ax[1].set_title("Each rule's equation (no-outage rows; other inputs at mean)")
    ax[1].legend(fontsize=8, loc="upper left")
    paths.append(_save(fig, out, "ch81_cubist_rules.png"))

    # --- Figure 2: active vs permutation importance
    _section("ch81 permutation")
    act = active_predictors(fit_c)
    gen = np.random.default_rng(1)
    base = np.sqrt(((fit_c.predict(r_test)[".pred"].values - r_test["margin"].values) ** 2).mean())
    rise = {}
    for c in ["crude", "crack", "util", "stocks", "outage"]:
        d = r_test.copy()
        d[c] = gen.permutation(d[c].values)
        rise[c] = float(np.sqrt(((fit_c.predict(d)[".pred"].values - d["margin"].values) ** 2).mean()) - base)
    print("active", act, {k: round(v, 3) for k, v in rise.items()})
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = list(rise)
    ax.barh(names, [rise[k] for k in names], color=[GREEN if rise[k] > 0.1 else GREY for k in names])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("rise in held-out RMSE when the column is shuffled ($/bbl)")
    ax.set_title(f"All {len(act)} predictors are 'active'; only 3 are needed")
    ax.invert_yaxis()
    paths.append(_save(fig, out, "ch81_permutation_vs_active.png"))

    # --- Figure 3: C5 decision regions
    _section("ch81 c5")
    fit_k = C5_rules(trees=1, min_n=30).fit(c_train, CF)
    gx = np.linspace(-3.2, 2.4, 140); gy = np.linspace(-55, 55, 140)
    G = pd.DataFrame([(a, b) for b in gy for a in gx], columns=["spread", "stocks_dev"])
    G["vol"] = float(c_train["vol"].median()); G["winter"] = 0; G["roll_days"] = 10
    pg = fit_k.predict(G, type="prob")[".pred_yes"].to_numpy().reshape(len(gy), len(gx))
    fig, ax = plt.subplots(figsize=(7, 5))
    cs = ax.contourf(gx, gy, pg, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.55)
    ax.contour(gx, gy, pg, levels=[0.5], colors="black", linewidths=1.5)
    yes = c_test["contango_next"] == "yes"
    ax.scatter(c_test["spread"][yes], c_test["stocks_dev"][yes], s=22, color=RED, edgecolor="white", label="held-out: yes")
    ax.scatter(c_test["spread"][~yes], c_test["stocks_dev"][~yes], s=22, color=BLUE, edgecolor="white", label="held-out: no")
    fig.colorbar(cs, ax=ax, label="predicted probability of contango next month")
    ax.set_xlim(-3.2, 2.4); ax.set_ylim(-55, 55)
    ax.set_xlabel("front spread, M1 minus M2 ($/bbl)"); ax.set_ylabel("stocks vs 5-year average (million bbl)")
    ax.set_title("C5 rule list: predicted probability, 100 held-out periods (black = 0.5)")
    ax.title.set_fontsize(9); ax.legend(loc="lower left", fontsize=8)
    acc = (fit_k.predict(c_test, type="class")[".pred_class"].values == c_test["contango_next"].values).mean()
    print("held-out accuracy", round(float(acc), 3))
    paths.append(_save(fig, out, "ch81_c5_boundary.png"))

    # --- Figure 4: bootstrap instability
    _section("ch81 bootstrap")
    def boot(data, seed):
        idx = np.random.default_rng(seed).integers(0, len(data), len(data))
        return data.iloc[idx].reset_index(drop=True)
    nr, cuts = [], []
    for b in range(30):
        rr = extract_rules(cubist_rules(committees=1).fit(boot(r_train, b), RF))
        nr.append(len(rr))
        mm = re.search(r"util [<>]=? ([0-9.]+)", " ".join(rr["rule"]))
        cuts.append(float(mm.group(1)) if mm else np.nan)
    thr = []
    for b in range(30):
        rr = extract_rules(C5_rules(trees=1, min_n=30).fit(boot(c_train, b), CF))
        top = rr.sort_values("n", ascending=False).iloc[0]["rule"]
        mm = re.search(r"spread (?:<=|>) (-?[0-9.]+)", top)
        thr.append(float(mm.group(1)) if mm else np.nan)
    vc = pd.Series(nr).value_counts().sort_index()
    print("rules per resample", vc.to_dict(), "cut range", np.nanmin(cuts), np.nanmax(cuts),
          "c5 spread thr n", int(np.sum(~np.isnan(thr))))
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    ax[0].bar(vc.index.astype(str), vc.values, color=[GREEN if i == 2 else GREY for i in vc.index])
    ax[0].set_xlabel("rules in the fitted list"); ax[0].set_ylabel("bootstrap resamples (of 30)")
    ax[0].set_title("Cubist: rules per resample")
    ax[1].hist(cuts, bins=np.arange(86.95, 88.35, 0.1), color=BLUE)
    ax[1].axvline(88, color="black", ls="--", label="true break 88")
    ax[1].set_xlabel("utilisation cut-point (%)"); ax[1].set_ylabel("bootstrap resamples (of 30)")
    ax[1].set_title("Cubist: where the break lands"); ax[1].legend(fontsize=8)
    ax[2].hist([t for t in thr if not np.isnan(t)], bins=12, color=ORANGE)
    ax[2].set_xlabel("spread threshold in the biggest C5 rule"); ax[2].set_ylabel("bootstrap resamples")
    ax[2].set_title(f"C5: spread threshold in the biggest rule ({sum(~np.isnan(thr))} of 30 name spread)")
    ax[2].title.set_fontsize(9)
    paths.append(_save(fig, out, "ch81_bootstrap_stability.png"))
    return paths


# =========================================================================== ch82
def outer_fold_rmse(res) -> pd.Series:
    """Per-outer-fold RMSE from the nested result's own held-out predictions."""
    pr = res.collect_predictions()
    return pr.groupby("outer_id").apply(lambda g: float(np.sqrt(np.mean((g["y"] - g[".pred"]) ** 2))))


def build_ch82(out: Path) -> list[Path]:
    from py_parsnip import linear_reg
    from py_rsample import nested_resamples, vfold_cv
    from py_tune import SelectionRule, nested_tune_grid, tune
    from py_workflows import workflow
    from py_workflowsets import WorkflowSet, nested_tune_per_group
    from py_yardstick import mae, metric_set, rmse

    rng = np.random.default_rng(42)
    n = 160
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["y"] = 2 * df["x1"] - df["x2"] + rng.normal(scale=0.5, size=n)
    wf = (workflow().add_formula("y ~ x1 + x2")
          .add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn")))
    grid = pd.DataFrame({"penalty": [0.001, 0.001, 0.1, 0.1, 1.0, 1.0],
                         "mixture": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]})
    inner = lambda d: vfold_cv(d, v=3, seed=2)  # noqa: E731
    design = nested_resamples(df, vfold_cv(df, v=3, seed=1), inner)
    best = SelectionRule("best", metric="rmse", maximize=False)
    res = nested_tune_grid(wf, design, grid=grid, metrics=metric_set(rmse, mae), seed=7, select=best)
    paths = []

    _section("ch82 inner vs outer")
    cm = res.collect_metrics().set_index("metric")
    sel = res.collect_selections().set_index("outer_id")["mean"]
    outer = outer_fold_rmse(res)
    print("outer mean/se", cm.loc["rmse", ["mean", "std_err"]].round(4).tolist())
    print("per fold inner-best", sel.round(3).tolist(), "outer", outer.round(3).tolist(),
          "mean outer", round(float(outer.mean()), 4))
    im = res.collect_inner_metrics()
    im = im[im["metric"] == "rmse"]
    cand = im.groupby(["outer_id", "penalty", "mixture"])["value"].mean().reset_index()
    labels = [f"{p:g}/{int(m)}" for p, m in zip(grid["penalty"], grid["mixture"])]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    xs = np.arange(len(grid))
    for (oid, g), colr in zip(cand.groupby("outer_id"), (BLUE, GREEN, ORANGE)):
        g = g.set_index(["penalty", "mixture"]).loc[list(zip(grid["penalty"], grid["mixture"]))]
        ax[0].plot(xs, g["value"].to_numpy(), marker="o", color=colr, label=f"{oid} analysis set")
    ax[0].set_xticks(xs); ax[0].set_xticklabels(labels)
    ax[0].set_xlabel("candidate: penalty / mixture"); ax[0].set_ylabel("inner 3-fold CV RMSE")
    ax[0].set_title("Inner scores of the 6 candidates, per outer fold"); ax[0].legend(fontsize=8)
    w = 0.35; fx = np.arange(len(outer))
    ax[1].bar(fx - w / 2, sel.loc[outer.index].to_numpy(), w, color=GREY, label="best inner score (what tuning sees)")
    ax[1].bar(fx + w / 2, outer.to_numpy(), w, color=GREEN, label="outer score (untouched rows)")
    ax[1].axhline(float(outer.mean()), color="black", ls="--", lw=1,
                  label=f"outer mean {outer.mean():.3f} (se {cm.loc['rmse', 'std_err']:.3f})")
    ax[1].set_xticks(fx); ax[1].set_xticklabels(outer.index); ax[1].set_ylim(0.3, 0.72)
    ax[1].set_ylabel("RMSE"); ax[1].set_title("Inner best vs outer, per outer fold")
    ax[1].legend(fontsize=8, loc="upper left")
    paths.append(_save(fig, out, "ch82_inner_vs_outer.png"))

    _section("ch82 comparisons")
    rule = SelectionRule("one_std_err", metric="rmse", maximize=False, order_by=["penalty"], descending=[True])
    res_se = nested_tune_grid(wf, design, grid=grid, metrics=metric_set(rmse, mae), seed=7, select=rule)
    o_se = outer_fold_rmse(res_se)
    print("outer means best", round(float(outer.mean()), 4), "one_std_err", round(float(o_se.mean()), 4))
    print("best", outer.round(3).tolist(), "one_std_err", o_se.round(3).tolist(),
          "picks", res_se.collect_selections()["penalty"].tolist())
    wf_x1 = workflow().add_formula("y ~ x1").add_model(linear_reg().set_engine("sklearn"))
    ws = WorkflowSet.from_workflows([wf, wf_x1], ids=["tuned", "x1_only"])
    nm = ws.nested_workflow_map(design, fn="nested_tune_grid", tuner_args={"tuned": {"grid": grid}},
                                metrics=metric_set(rmse), seed=7)
    print(nm.collect_metrics())

    def series(name, seed, slope, noise):
        r = np.random.default_rng(seed); m = 120
        d = pd.DataFrame({"x1": r.normal(size=m), "x2": r.normal(size=m), "series": name})
        d["y"] = slope * d.x1 - d.x2 + r.normal(scale=noise, size=m)
        return d

    g = pd.concat([series("a", 10, 2.0, 0.3), series("b", 11, 0.5, 1.5)], ignore_index=True)
    pg = nested_tune_per_group(wf, g, "series", outside=vfold_cv, outside_args={"v": 3, "seed": 1},
                               inside=vfold_cv, inside_args={"v": 3, "seed": 2},
                               tuner_args={"grid": grid}, metrics=metric_set(rmse), seed=7)
    print(pg.collect_metrics())
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))

    def dots(a, groups, title, ylabel="outer-fold RMSE"):
        for i, (lab, vals, colr) in enumerate(groups):
            vals = np.asarray(vals, dtype=float)
            a.scatter(np.full(len(vals), i) + np.linspace(-0.08, 0.08, len(vals)), vals, color=colr, s=36, zorder=3)
            a.errorbar(i + 0.25, vals.mean(), yerr=vals.std(ddof=1) / np.sqrt(len(vals)), color="black",
                       marker="D", ms=5, capsize=4, zorder=4)
        a.set_xticks(range(len(groups))); a.set_xticklabels([g_[0] for g_ in groups], fontsize=8)
        a.set_xlim(-0.5, len(groups) - 0.5); a.set_ylabel(ylabel); a.set_title(title, fontsize=10)

    dots(ax[0], [("best", outer.to_numpy(), BLUE), ("one_std_err", o_se.to_numpy(), ORANGE)],
         "Selection rule: outer RMSE per fold")
    pp = nm.collect_predictions()
    wfr = {k: pp[pp["wflow_id"] == k].groupby("outer_id").apply(
        lambda d: float(np.sqrt(np.mean((d["y"] - d[".pred"]) ** 2)))) for k in ("tuned", "x1_only")}
    dots(ax[1], [(k, v.to_numpy(), c) for (k, v), c in zip(wfr.items(), (GREEN, RED))],
         "Workflows on one design")
    gm = pg.collect_metrics(summarize=False)
    print(gm.head(6))
    gm = gm[gm["metric"] == "rmse"]
    gr = {k: gm[gm["group"] == k]["value"] for k in ("a", "b")}
    dots(ax[2], [(f"series {k}", v.to_numpy(), c) for (k, v), c in zip(gr.items(), (GREEN, ORANGE))],
         "Per-series nested design")
    print("workflows", {k: v.round(3).tolist() for k, v in wfr.items()}, "groups", {k: v.round(3).tolist() for k, v in gr.items()})
    fig.text(0.5, 0.0, "dots: the 3 outer folds; diamond with bar: mean and standard error", ha="center", fontsize=8)
    paths.append(_save(fig, out, "ch82_nested_comparisons.png"))
    return paths


# =========================================================================== ch83
def build_ch83(out: Path) -> list[Path]:
    from py_parsnip import boost_tree, linear_reg, multi_predict, nearest_neighbor

    rng = np.random.default_rng(3)
    n = 160
    x1, x2, x3 = rng.normal(size=(3, n))
    y = 2.0 * x1 - x2 + 0.5 * x3 ** 2 + rng.normal(scale=0.3, size=n)
    df = pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})
    train, test = df.iloc[:120].reset_index(drop=True), df.iloc[120:].reset_index(drop=True)
    F = "y ~ x1 + x2 + x3"
    rmse = lambda p: float(np.sqrt(np.mean((test["y"].to_numpy() - p) ** 2)))  # noqa: E731
    paths = []

    _section("ch83 curves")
    knn = nearest_neighbor(neighbors=30).set_engine("sklearn").set_mode("regression").fit(train, F)
    ks = list(range(1, 31))
    mp = multi_predict(knn, test, neighbors=ks)
    rk = {k: rmse(g[".pred"].to_numpy()) for k, g in mp.groupby("neighbors")}
    xgb = (boost_tree(trees=60, learn_rate=0.1, tree_depth=3).set_engine("xgboost")
           .set_mode("regression").fit(train, F))
    ts = list(range(1, 61))
    mt = xgb.multi_predict(test, trees=ts)
    rt = {k: rmse(g[".pred"].to_numpy()) for k, g in mt.groupby("trees")}
    lin = linear_reg(penalty=0.1, mixture=1.0).set_engine("sklearn").fit(train, F)
    pens = sorted({float(v) for v in np.logspace(-3, 0.3, 25)} | {0.001, 0.1, 1.0})
    mpen = lin.multi_predict(test, penalty=pens)
    rp = {k: rmse(g[".pred"].to_numpy()) for k, g in mpen.groupby("penalty")}
    print("knn 1/5/15", [round(rk[k], 4) for k in (1, 5, 15)], "best k", min(rk, key=rk.get), round(min(rk.values()), 4))
    print("trees 5/20/60", [round(rt[k], 4) for k in (5, 20, 60)])
    print("penalty 0.001/0.1/1.0", [round(rp[v], 4) for v in (0.001, 0.1, 1.0)], "min at", round(min(rp, key=rp.get), 4), round(min(rp.values()), 4))
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    ax[0].plot(list(rk), list(rk.values()), marker="o", ms=3.5, color=BLUE)
    for k in (1, 5, 15):
        ax[0].scatter([k], [rk[k]], color=RED, zorder=3, s=40)
        ax[0].annotate(str(k), (k, rk[k]), textcoords="offset points", xytext=(5, 6), fontsize=8)
    ax[0].set_xlabel("neighbors"); ax[0].set_ylabel("held-out RMSE (40 rows)")
    ax[0].set_title("nearest_neighbor: neighbors=1..30")
    ax[1].plot(list(rt), list(rt.values()), color=GREEN)
    for k in (5, 20, 60):
        ax[1].scatter([k], [rt[k]], color=RED, zorder=3, s=40)
        ax[1].annotate(str(k), (k, rt[k]), textcoords="offset points", xytext=(5, 6), fontsize=8)
    ax[1].set_xlabel("boosting rounds (trees)"); ax[1].set_ylabel("held-out RMSE (40 rows)")
    ax[1].set_title("xgboost boost_tree: trees=1..60")
    ax[2].plot(list(rp), list(rp.values()), marker="o", ms=3.5, color=ORANGE)
    for v in (0.001, 0.1, 1.0):
        ax[2].scatter([v], [rp[v]], color=RED, zorder=3, s=40)
    ax[2].set_xscale("log"); ax[2].set_xlabel("penalty (log scale)"); ax[2].set_ylabel("held-out RMSE (40 rows)")
    ax[2].set_title("linear_reg lasso: penalty 0.001..2")
    paths.append(_save(fig, out, "ch83_validation_curves.png"))

    _section("ch83 parity")
    mt3 = xgb.multi_predict(test, trees=[5, 20, 60])
    sub = mt3.loc[mt3.trees == 20, ".pred"].to_numpy()
    ref = (boost_tree(trees=20, learn_rate=0.1, tree_depth=3).set_engine("xgboost")
           .set_mode("regression").fit(train, F).predict(test)[".pred"].to_numpy())
    diff = float(np.max(np.abs(sub - ref)))
    print("max abs diff trees=20", diff)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].scatter(ref, sub, s=22, color=GREEN)
    lim = [min(ref.min(), sub.min()), max(ref.max(), sub.max())]
    ax[0].plot(lim, lim, color=GREY, ls="--")
    ax[0].set_xlabel("prediction from a real 20-tree refit"); ax[0].set_ylabel("prediction from multi_predict(trees=20)")
    ax[0].set_title(f"Sub-model equals refit (largest gap {diff})")
    for k, colr in ((5, ORANGE), (20, BLUE), (60, GREEN)):
        ax[1].scatter(test["y"], mt3.loc[mt3.trees == k, ".pred"], s=20, color=colr, label=f"trees={k} (RMSE {rt[k]:.3f})", alpha=0.8)
    lim = [test["y"].min(), test["y"].max()]
    ax[1].plot(lim, lim, color=GREY, ls="--")
    ax[1].set_xlabel("actual y (held-out)"); ax[1].set_ylabel("predicted y")
    ax[1].set_title("Three sub-models of one 60-tree fit"); ax[1].legend(fontsize=8, loc="upper left")
    paths.append(_save(fig, out, "ch83_submodel_parity.png"))
    return paths


BUILDERS = {"ch79": build_ch79, "ch80": build_ch80, "ch81": build_ch81, "ch82": build_ch82, "ch83": build_ch83}


def main(argv: list[str]) -> None:
    out = Path(argv[1]) if len(argv) > 1 else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    only = argv[2:] or list(BUILDERS)
    for key in only:
        BUILDERS[key](out)


if __name__ == "__main__":
    main(sys.argv)
