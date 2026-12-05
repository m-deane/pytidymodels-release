#!/usr/bin/env python3
"""Figures for the g04 chapters (time-series forecasting, panels, reconciliation, volatility).

    python textbook/scripts/generate_review2_g04_timeseries_figures.py

Every quantity drawn is computed with py-tidymodels on seeded synthetic data or on the
bundled sample files (air passengers, refinery margins, European gas demand, commodity
futures). The printed numbers match the ones quoted in the chapters.
"""
from __future__ import annotations

import logging
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")
logging.getLogger("pymc").setLevel(logging.ERROR)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
DATA = REPO / "_md" / "__data"
AP = REPO / "react-dashboard" / "backend" / "sample_data" / "airpassengers.csv"
C = ay.CYCLE  # amber, teal, purple, blue, coral, green
SAVE = dict(dpi=150, bbox_inches="tight")
WRITTEN: list[str] = []


def save(fig, name: str) -> None:
    path = IMAGES / name
    fig.savefig(path, **SAVE)
    plt.close(fig)
    assert path.exists() and path.stat().st_size > 0, name
    WRITTEN.append(name)
    print("wrote", name)


def rmse_of(y, p) -> float:
    return float(np.sqrt(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2)))


SARIMA = dict(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=1,
              seasonal_differences=1, seasonal_ma=1, seasonal_period=12)


# --------------------------------------------------------------------------- ch23
def fig_ch23() -> None:
    from py_parsnip import exp_smoothing
    from py_reconcile.hierarchy import HierarchySpec
    from py_reconcile.methods import BottomUp, MinTrace, OptimalCombination, TopDown
    from py_reconcile.reconciler import reconcile
    from py_workflows.workflow import workflow

    rng = np.random.default_rng(42)
    dates = pd.date_range("2018-01-01", periods=60, freq="MS")
    stores = {"North": ["N1", "N2", "N3"], "South": ["S1", "S2", "S3"]}
    rows = []
    for region, names in stores.items():
        for k, store in enumerate(names):
            t = np.arange(60)
            y = 100 + 40 * k + 0.8 * t + 12 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 5, 60)
            rows.append(pd.DataFrame({"date": dates, "region": region, "store": store, "sales": y}))
    data = pd.concat(rows, ignore_index=True)
    hierarchy = HierarchySpec.from_groups(data, levels=["region", "store"])

    wide = data.pivot(index="date", columns="store", values="sales")
    series = pd.DataFrame({"Total": wide.sum(axis=1)})
    for region, names in stores.items():
        series[region] = wide[names].sum(axis=1)
        for store in names:
            series[f"{region}/{store}"] = wide[store]
    series = series[list(hierarchy.names)]
    train, test = series.iloc[:48], series.iloc[48:].reset_index(drop=True)

    base, resid = {}, {}
    for name in hierarchy.names:
        d = pd.DataFrame({"date": train.index, "y": train[name].values})
        spec = exp_smoothing(trend="additive", season="additive", seasonal_period=12)
        fit = workflow().add_formula("y ~ date").add_model(spec).fit(d)
        base[name] = fit.forecast(horizon=12)[".pred"].values
        out = fit.extract_outputs()[0]
        resid[name] = out.loc[out["split"] == "train", "residuals"].dropna().values[-48:]
    base, resid = pd.DataFrame(base), pd.DataFrame(resid)

    methods = {"BottomUp": BottomUp(), "MinTrace ols": MinTrace("ols"),
               "MinTrace wls": MinTrace("wls"), "OptimalCombination": OptimalCombination()}
    results = reconcile(base, hierarchy, list(methods.values()), residuals=resid)
    results.append(reconcile(base, hierarchy, TopDown(), residuals=train.reset_index(drop=True)))
    names = list(methods) + ["TopDown"]
    rows = {}
    for name, res in zip(names, results):
        m = res.collect_metrics(truth=test)
        m = m[m["metric"] == "_rmse"]
        rows[name] = m.groupby("level")["value"].mean()
    raw = {lvl: np.mean([np.sqrt(((base[s] - test[s]) ** 2).mean()) for s in members])
           for lvl, members in hierarchy.level_map}
    rows["base (unreconciled)"] = pd.Series(raw)
    table = pd.DataFrame(rows).T[["total", "region", "store"]]
    print(table.round(1))

    fig, ax = plt.subplots(figsize=(9, 4.2))
    order = ["base (unreconciled)", "BottomUp", "TopDown", "MinTrace ols", "MinTrace wls", "OptimalCombination"]
    width = 0.13
    x = np.arange(3)
    for i, name in enumerate(order):
        ax.bar(x + (i - 2.5) * width, table.loc[name].values, width, label=name, color=C[i % len(C)])
    ax.set_xticks(x, ["total (1 series)", "region (2 series)", "store (6 series)"])
    ax.set_ylabel("held-out RMSE, mean over series")
    ax.set_title("Reconciliation changes little here; coherence is the gain")
    ax.set_ylim(0, 16)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper right")
    save(fig, "ch23_reconciliation_rmse_by_level.png")


# --------------------------------------------------------------------------- ch40
def fig_ch40() -> None:
    from py_parsnip import croston_reg, tbats_reg, window_reg
    from py_workflows import workflow

    rng = np.random.default_rng(2)
    n = 48
    date = pd.date_range("2021-01-01", periods=n, freq="MS")
    season = 8 * np.sin(2 * np.pi * np.arange(n) / 12)
    sales = 40 + 0.3 * np.arange(n) + season + rng.normal(0, 1.2, n)
    ts = pd.DataFrame({
        "date": date, "sales": sales,
        "demand": rng.choice([0.0, 0.0, 0.0, 4.0, 7.0, 12.0], size=n),
        "y1": sales, "y2": 0.6 * sales + rng.normal(0, 2, n), "x1": rng.normal(0, 1, n),
    })
    h = 12
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    ax = axes[0]
    ax.plot(ts["date"], ts["sales"], color=ay.AYU_MUTED, label="sales")
    for ws, col in [(3, C[0]), (12, C[2])]:
        f = workflow().add_formula("sales ~ date").add_model(window_reg(window_size=ws, method="mean")).fit(ts).forecast(horizon=h)
        ax.plot(f["date"], f[".pred"], color=col, label=f"window_reg, window {ws}")
    f = workflow().add_formula("sales ~ date").add_model(
        tbats_reg(seasonal_period=[12], use_arma_errors=False, use_box_cox=False, use_trend=True)).fit(ts).forecast(horizon=h)
    ax.plot(f["date"], f[".pred"], color=C[1], label="tbats_reg [12]")
    ax.set_title("Flat window baselines vs a seasonal forecast")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    ax.bar(ts["date"], ts["demand"], width=20, color=ay.AYU_MUTED, label="demand")
    f = workflow().add_formula("demand ~ date").add_model(croston_reg(method="classic")).fit(ts).forecast(horizon=h)
    ax.plot(f["date"], f[".pred"], color=C[0], lw=2.5, label="croston_reg (classic)")
    ax.axhline(ts["demand"].mean(), color=C[4], ls="--", lw=1, label="overall mean")
    ax.set_title("Intermittent demand: one flat rate")
    ax.legend(fontsize=8, frameon=False)
    fig.autofmt_xdate()
    save(fig, "ch40_special_forecasts.png")


# --------------------------------------------------------------------------- ch132
def fig_ch132() -> None:
    import py_parsnip as pp

    ap = pd.read_csv(AP, parse_dates=["date"])
    train, test = ap.iloc[:-12], ap.iloc[-12:]
    specs = {
        "seasonal naive": pp.naive_reg(strategy="seasonal_naive", seasonal_period=12),
        "drift": pp.naive_reg(strategy="drift"),
        "window mean (12)": pp.window_reg(window_size=12),
        "SARIMA (statsmodels)": pp.arima_reg(**SARIMA),
        "auto_arima, period 12": pp.arima_reg(seasonal_period=12).set_engine("auto_arima"),
        "ETS (A trend, M season)": pp.exp_smoothing(trend="additive", season="multiplicative", seasonal_period=12),
        "stl_reg (12)": pp.stl_reg(seasonal_period=12),
        "theta_reg (12)": pp.theta_reg(seasonal_period=12),
        "tbats_reg [12]": pp.tbats_reg(seasonal_period=[12], use_arma_errors=False, use_box_cox=False),
        "croston_reg": pp.croston_reg(),
        "nnetar_reg (defaults)": pp.nnetar_reg(seasonal_period=12),
        "recursive linear, 12 lags": pp.recursive_reg(pp.linear_reg(), lags=12),
    }
    preds, scores = {}, {}
    for name, spec in specs.items():
        p = spec.fit(train, "passengers ~ date").predict(test)[".pred"].to_numpy()
        preds[name] = p
        scores[name] = rmse_of(test["passengers"], p)
    order = sorted(scores, key=scores.get)
    print({k: round(scores[k], 1) for k in order})

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    ax.barh(order[::-1], [scores[k] for k in order[::-1]], color=[C[1] if scores[k] < 25 else C[0] if scores[k] < 60 else C[4] for k in order[::-1]])
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500], ["20", "50", "100", "200", "500"])
    ax.minorticks_off()
    ax.set_xlabel("RMSE on the last 12 months (log scale)")
    ax.set_title("Same series, same split, twelve specs")
    ax = axes[1]
    ax.plot(ap["date"].iloc[-48:], ap["passengers"].iloc[-48:], color=ay.AYU_TEXT, label="actual")
    for name, col in zip(order[:3] + ["croston_reg"], [C[1], C[3], C[2], C[0]]):
        ax.plot(test["date"], preds[name], color=col, label=f"{name} ({scores[name]:.0f})")
    ax.axvline(test["date"].iloc[0], color=ay.AYU_BORDER, ls=":")
    ax.set_title("Best three against croston_reg (nnetar_reg, RMSE 482, is off the chart)")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    save(fig, "ch132_model_family_holdout.png")


# --------------------------------------------------------------------------- ch133
def fig_ch133() -> None:
    import py_parsnip as pp
    from py_workflows import workflow
    from py_yardstick import interval_coverage

    ap = pd.read_csv(AP, parse_dates=["date"])
    train, test = ap.iloc[:-12], ap.iloc[-12:]
    fit = workflow().add_formula("passengers ~ date").add_model(pp.arima_reg(**SARIMA)).fit(train)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(ap["date"].iloc[-48:], ap["passengers"].iloc[-48:], color=ay.AYU_TEXT, label="actual")
    for lvl, alpha in [(0.9, 0.18), (0.5, 0.32)]:
        f = fit.forecast(horizon=12, conf_level=lvl)
        ax.fill_between(f["date"], f[".pred_lower"], f[".pred_upper"], color=C[1], alpha=alpha, label=f"{int(lvl * 100)}% interval")
        if lvl == 0.9:
            cov = float(((test["passengers"].to_numpy() >= f[".pred_lower"].to_numpy()) & (test["passengers"].to_numpy() <= f[".pred_upper"].to_numpy())).mean())
            width = float((f[".pred_upper"] - f[".pred_lower"]).mean())
    ax.plot(f["date"], f[".pred"], color=C[0], label="SARIMA forecast")
    ax.axvline(test["date"].iloc[0], color=ay.AYU_BORDER, ls=":")
    ax.set_title(f"12-step SARIMA forecast; 90% band covers {cov:.0%} of the holdout, mean width {width:.0f}")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    fig.autofmt_xdate()
    save(fig, "ch133_forecast_interval_bands.png")


# --------------------------------------------------------------------------- ch134
def fig_ch134() -> None:
    import py_parsnip as pp

    g = pd.read_csv(DATA / "european_gas_demand_weather_data.csv", parse_dates=["date"])
    a = g[g["country"] == "Austria"][["date", "gas_demand"]].sort_values("date")
    a = a[a["date"] >= "2016-01-01"].reset_index(drop=True)
    train, test = a.iloc[:-28], a.iloc[-28:]
    specs = {
        "seasonal naive (7)": pp.naive_reg(strategy="seasonal_naive", seasonal_period=7),
        "seasonal_reg (7, 365)": pp.seasonal_reg(seasonal_period_1=7, seasonal_period_2=365),
        "tbats_reg ([7, 365])": pp.tbats_reg(seasonal_period=[7, 365], use_arma_errors=False, use_box_cox=False),
    }
    fig, ax = plt.subplots(figsize=(9.5, 4.2))
    hist = a.iloc[-84:-28]
    ax.plot(hist["date"], hist["gas_demand"], color=ay.AYU_MUTED, label="history")
    ax.plot(test["date"], test["gas_demand"], color=ay.AYU_TEXT, lw=2, label="actual")
    for (name, spec), col in zip(specs.items(), [C[4], C[0], C[1]]):
        p = spec.fit(train, "gas_demand ~ date").predict(test)[".pred"].to_numpy()
        ax.plot(test["date"], p, color=col, label=f"{name}: RMSE {rmse_of(test['gas_demand'], p):.0f}")
    ax.set_title("Austria daily gas demand: 28-day holdout with weekly and yearly seasons")
    ax.legend(fontsize=8, frameon=False)
    fig.autofmt_xdate()
    save(fig, "ch134_two_seasons_holdout.png")


# --------------------------------------------------------------------------- ch135
def fig_ch135() -> None:
    import py_parsnip as pp
    from py_workflows import workflow

    r = pd.read_csv(DATA / "refinery_margins.csv", parse_dates=["date"])
    d = r[["date", "country", "refinery_kbd"]]
    train, test = d[d["date"] <= "2020-12-01"], d[d["date"] > "2020-12-01"]
    wf = workflow().add_formula("refinery_kbd ~ date").add_model(pp.arima_reg(**SARIMA))
    nested = wf.fit_nested(train, group_col="country")
    pred = nested.predict(test).reset_index(drop=True)
    parts = []
    for grp, pg in pred.groupby("country", sort=False):
        te = test[test["country"] == grp].sort_values("date")
        assert len(te) == len(pg), grp
        parts.append(pg.assign(date=te["date"].to_numpy()))
    pred = pd.concat(parts, ignore_index=True)
    groups = ["Denmark", "Norway", "Germany"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharex=True)
    for ax, grp in zip(axes, groups):
        h = train[train["country"] == grp].iloc[-36:]
        te = test[test["country"] == grp]
        pr = pred[pred["country"] == grp]
        ax.plot(h["date"], h["refinery_kbd"], color=ay.AYU_MUTED)
        ax.plot(te["date"], te["refinery_kbd"], color=ay.AYU_TEXT, label="actual")
        ax.plot(pr["date"], pr[".pred"], color=C[0], label="per-country SARIMA")
        ax.axvline(te["date"].iloc[0], color=ay.AYU_BORDER, ls=":")
        ax.set_title(grp)
    axes[0].legend(fontsize=8, frameon=False)
    axes[0].set_ylabel("refinery_kbd")
    fig.suptitle("fit_nested: one SARIMA per country, scored on 2021", y=1.02)
    fig.autofmt_xdate()
    save(fig, "ch135_nested_forecasts_by_country.png")


# --------------------------------------------------------------------------- ch136
def fig_ch136() -> None:
    import py_parsnip as pp

    ap = pd.read_csv(AP, parse_dates=["date"])
    train, test = ap.iloc[:-12], ap.iloc[-12:]
    base = pp.arima_reg(**SARIMA).fit(train, "passengers ~ date").predict(test)[".pred"].to_numpy()
    hyb = pp.arima_boost(trees=100, tree_depth=3, learn_rate=0.1, **SARIMA).fit(train, "passengers ~ date").predict(test)[".pred"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    ax.plot(ap["date"].iloc[-36:], ap["passengers"].iloc[-36:], color=ay.AYU_TEXT, label="actual")
    ax.plot(test["date"], base, color=C[1], label=f"arima_reg: RMSE {rmse_of(test['passengers'], base):.1f}")
    ax.plot(test["date"], hyb, color=C[0], label=f"arima_boost: RMSE {rmse_of(test['passengers'], hyb):.1f}")
    ax.set_title("Hybrid and base forecasts, last 12 months")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    ax.bar(np.arange(12), hyb - base, color=C[2])
    ax.axhline(0, color=ay.AYU_BORDER, lw=1)
    ax.set_xlabel("horizon step")
    ax.set_ylabel("boosted stage: hybrid minus base")
    ax.set_title("What the tree stage added")
    fig.autofmt_xdate()
    save(fig, "ch136_hybrid_vs_base_airline.png")


# --------------------------------------------------------------------------- ch137
def fig_ch137() -> None:
    import py_parsnip as pp
    from py_workflows import workflow

    r0 = pd.read_csv(DATA / "refinery_margins.csv", parse_dates=["date"])
    m = r0[r0["country"] == "Algeria"][["date", "brent", "wti"]].reset_index(drop=True)
    m["lb"], m["lw"] = np.log(m["brent"]), np.log(m["wti"])
    train = m.iloc[:-12]
    fit = workflow().add_formula("lb + lw ~ date").add_model(pp.vecm_reg(k_ar_diff=1, coint_rank=1)).fit(train)
    fc = fit.forecast(horizon=12)

    raw = pd.read_csv(DATA / "all_commodities_futures_collection.csv", parse_dates=["date"])
    p = (raw.pivot_table(index="date", columns="ticker", values="close")
         .loc["2022-01-01":, ["CL=F", "BZ=F"]].dropna().reset_index())
    p.columns = ["date", "wti", "brent"]
    r = pd.DataFrame({"date": p["date"], "rw": 100 * np.log(p["wti"]).diff(),
                      "rb": 100 * np.log(p["brent"]).diff()}).dropna().reset_index(drop=True)
    gfit = workflow().add_formula("rw ~ date").add_model(pp.garch_reg(p=1, q=1)).fit(r)
    gf = gfit.forecast(horizon=60)
    coefs = gfit.extract_outputs()[1].set_index("variable")["coefficient"]
    uncond = float(coefs["omega"] / (1 - coefs["alpha[1]"] - coefs["beta[1]"]))
    out = gfit.extract_outputs()[0]
    vcol = "conditional_variance" if "conditional_variance" in out.columns else None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    ax = axes[0]
    ax.plot(m["date"].iloc[-48:], m["lb"].iloc[-48:], color=C[3], label="log Brent")
    ax.plot(m["date"].iloc[-48:], m["lw"].iloc[-48:], color=C[1], label="log WTI")
    ax.plot(fc["date"], fc[".pred_lb"], color=C[3], ls="--")
    ax.plot(fc["date"], fc[".pred_lw"], color=C[1], ls="--")
    ax.axvline(m["date"].iloc[-12], color=ay.AYU_BORDER, ls=":")
    ax.set_title("vecm_reg: 12-month forecast (dashed)")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    if vcol:
        hist = out[out["split"] == "train"] if "split" in out else out
        ax.plot(np.arange(-len(hist[-250:]), 0), hist[vcol].to_numpy()[-250:], color=ay.AYU_MUTED, label="in-sample conditional variance")
    ax.plot(np.arange(len(gf)), gf[".pred_variance"].to_numpy(), color=C[0], lw=2, label="garch_reg forecast variance")
    ax.axhline(uncond, color=C[4], ls="--", label=f"unconditional {uncond:.2f}")
    ax.set_xlabel("trading days from the end of the sample")
    ax.set_title("garch_reg: variance reverts to its long-run level")
    ax.legend(fontsize=8, frameon=False)
    fig.autofmt_xdate()
    save(fig, "ch137_vecm_and_garch_forecasts.png")


# --------------------------------------------------------------------------- ch103
def fig_ch103() -> None:
    from py_parsnip import stoch_vol_reg

    SEED = 103
    rng = np.random.default_rng(SEED)
    n_sv = 150
    h_true = np.zeros(n_sv)
    h_true[0] = -0.5
    shock = rng.normal(0, 0.35, n_sv)
    for t in range(1, n_sv):
        h_true[t] = -0.5 + 0.95 * (h_true[t - 1] + 0.5) + shock[t]
    ret = np.exp(h_true / 2) * rng.standard_normal(n_sv)
    returns = pd.DataFrame({"date": pd.bdate_range("2024-01-01", periods=n_sv), "ret": ret})
    spec = stoch_vol_reg(mean="zero").set_engine("pymc", draws=200, tune=200, chains=2, random_seed=SEED)
    fit = spec.fit(returns, "ret ~ date")
    out = fit.extract_outputs()[0]
    one_step = out["conditional_variance"].to_numpy()
    smoothed = np.exp(out["log_variance"].to_numpy())
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.plot(returns["date"], np.exp(h_true), color=ay.AYU_TEXT, lw=2, label="true variance")
    ax.plot(returns["date"], smoothed, color=C[2], label="smoothed state (uses the whole sample)")
    ax.plot(returns["date"], one_step, color=C[0], label="one-step variance (causal)")
    ax.set_ylabel("variance")
    ax.set_title("stoch_vol_reg: the smoothed path leans on future returns; the one-step path does not")
    ax.legend(fontsize=8, frameon=False)
    fig.autofmt_xdate()
    save(fig, "ch103_sv_smoothed_vs_one_step.png")


# --------------------------------------------------------------------------- ch31
def fig_ch31() -> None:
    """Run the chapter's own fences through the VaR block, then plot what they computed."""
    import contextlib
    import io
    import re

    text = (REPO / "textbook" / "textbook" / "chapters" / "31-financial-time-series-analysis.md").read_text()
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    ns: dict = {}
    cwd = os.getcwd()
    os.chdir(REPO)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            for b in blocks[:10]:
                exec(compile(b, "ch31", "exec"), ns)
    finally:
        os.chdir(cwd)
    k, HOLD = ns["k"], ns["HOLD"]
    r_oos = ns["r_oos"]
    h_garch, roll20 = ns["h_garch"], ns["roll20"]
    var_garch, var_hist = ns["var_garch"], ns["var_hist"]
    x = np.arange(HOLD)
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.2]})
    ax = axes[0]
    ax.plot(x, np.sqrt(h_garch), color=C[0], label="GARCH(1,1)-t one-day volatility")
    ax.plot(x, np.sqrt(roll20), color=C[3], label="20-day rolling volatility")
    ax.axhline(np.sqrt(ns["h_const"][0]), color=C[4], ls="--", label="constant (training) volatility")
    ax.set_ylabel("daily volatility, %")
    ax.set_title("WTI, last 250 trading days before April 2020: three one-day variance forecasts")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    ax.plot(x, r_oos, color=ay.AYU_MUTED, lw=1, label="daily return, %")
    ax.plot(x, var_garch, color=C[0], label="GARCH 1% VaR")
    ax.axhline(var_hist[0], color=C[4], ls="--", label="historical-simulation 1% VaR")
    hit = r_oos < var_garch
    ax.scatter(x[hit], r_oos[hit], color=C[4], zorder=3, s=26, label=f"GARCH breaches ({int(hit.sum())})")
    ax.set_xlabel("trading day in the test window")
    ax.set_ylabel("return, %")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    save(fig, "ch31_garch_var_backtest.png")


FIGS = [fig_ch23, fig_ch31, fig_ch40, fig_ch132, fig_ch133, fig_ch134, fig_ch135, fig_ch136, fig_ch137, fig_ch103]

if __name__ == "__main__":
    only = set(sys.argv[1:])
    for f in FIGS:
        if only and f.__name__.replace("fig_", "") not in only:
            continue
        f()
    print("done:", WRITTEN)
