#!/usr/bin/env python3
"""Figures for the g03 chapters (uncertainty, Bayes, vintage backtesting).

    python textbook/scripts/generate_review2_g03_uncert_bayes_backtest_figures.py

Every quantity drawn is computed with py-tidymodels on seeded synthetic data or on
the bundled ``preem`` file. Printed numbers are the ones quoted in the chapters.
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


# --------------------------------------------------------------------------- ch45
def fig_ch45() -> None:
    from py_parsnip import boost_tree, linear_reg
    from py_workflows import workflow

    rng = np.random.default_rng(45)
    n = 800
    x = rng.uniform(0, 10, n)
    y = 2.0 * x + rng.normal(0, 0.4 + 0.35 * x)
    df = pd.DataFrame({"x": x, "y": y})
    train, test = df.iloc[:560], df.iloc[560:].sort_values("x").reset_index(drop=True)

    q_spec = boost_tree(trees=80, tree_depth=3, learn_rate=0.1,
                        quantiles=[0.05, 0.5, 0.95], engine="xgboost")
    q_fit = workflow().add_formula("y ~ x").add_model(q_spec).fit(train)
    qp = q_fit.predict(test)
    lm_fit = workflow().add_formula("y ~ x").add_model(linear_reg()).fit(train)
    cp = lm_fit.conformal_predict(test, alpha=0.10, method="split", random_state=45)

    def stats(lo, hi):
        ins = ((test["y"] >= lo) & (test["y"] <= hi)).mean()
        return float(ins), float((hi - lo).mean())

    qc, qw = stats(qp[".pred_q05"], qp[".pred_q95"])
    cc, cw = stats(cp[".pred_lower"], cp[".pred_upper"])
    print(f"ch45 quantile coverage {qc:.3f} width {qw:.2f}; conformal coverage {cc:.3f} width {cw:.2f}")
    # width in the low-x and high-x halves
    lo_half = test["x"] < 5
    for lab, lo, hi in [("quantile", qp[".pred_q05"], qp[".pred_q95"]),
                        ("conformal", cp[".pred_lower"], cp[".pred_upper"])]:
        w = hi - lo
        print(f"ch45 {lab} mean width x<5: {w[lo_half].mean():.2f}  x>=5: {w[~lo_half].mean():.2f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, lo, hi, mid, title, col, cov, wid in [
        (axes[0], qp[".pred_q05"], qp[".pred_q95"], qp[".pred_q50"],
         "boost_tree(quantiles=[0.05, 0.5, 0.95])", C[1], qc, qw),
        (axes[1], cp[".pred_lower"], cp[".pred_upper"], cp[".pred"],
         "linear_reg + conformal_predict(alpha=0.10)", C[0], cc, cw),
    ]:
        ax.scatter(test["x"], test["y"], s=9, color=ay.AYU_MUTED, alpha=0.7, label="test rows")
        ax.fill_between(test["x"], lo, hi, color=col, alpha=0.25, label="90% band")
        ax.plot(test["x"], mid, color=col, lw=1.6, label="centre")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("x")
        ax.text(0.03, 0.95, f"coverage {cov:.2f}, mean width {wid:.1f}", transform=ax.transAxes,
                va="top", fontsize=9, color=ay.AYU_TEXT)
    axes[0].set_ylabel("y")
    axes[0].legend(loc="lower right", fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "ch45_quantile_vs_conformal_band.png")


# --------------------------------------------------------------------------- ch43
def fig_ch43() -> None:
    from py_parsnip import lm_gam
    from py_workflows import workflow

    rng = np.random.default_rng(42)
    n = 80
    x1 = rng.normal(0, 1, n)
    x2 = rng.normal(0, 1, n)
    y = 2.0 * x1 - 0.8 * x2 + 0.35 * np.sin(2.0 * x1) + rng.normal(0, 0.2, n)
    train = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    fit = workflow().add_formula("y ~ x1 + x2").add_model(lm_gam(n_splines=8)).fit(train)
    outputs, _, _ = fit.extract_outputs()
    order = np.argsort(x1)
    corr = outputs["gam_correction"].to_numpy()
    print("ch43 mean |gam_correction|:", round(float(np.abs(corr).mean()), 3))
    lm_resid = (outputs["actuals"] - outputs["lm_fitted"]).to_numpy()
    print("ch43 rmse linear stage:", round(float(np.sqrt(np.mean(lm_resid ** 2))), 3),
          "| after correction:", round(float(np.sqrt(np.mean((outputs['actuals'] - outputs['fitted']) ** 2))), 3))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.scatter(x1, lm_resid, s=14, color=ay.AYU_MUTED, label="residual of the linear stage")
    ax.plot(x1[order], corr[order], color=C[1], lw=2, label="gam_correction (stage 2)")
    ax.plot(x1[order], 0.35 * np.sin(2.0 * x1[order]), color=C[0], lw=1.4, ls="--",
            label="true leftover 0.35 sin(2 x1)")
    ax.set_xlabel("x1")
    ax.set_ylabel("leftover")
    ax.set_title("What stage 2 learns")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    ax.scatter(outputs["actuals"], outputs["lm_fitted"], s=14, color=C[2], alpha=0.8, label="linear stage")
    ax.scatter(outputs["actuals"], outputs["fitted"], s=14, color=C[1], alpha=0.8, label="linear + GAM")
    lim = [outputs["actuals"].min(), outputs["actuals"].max()]
    ax.plot(lim, lim, color=ay.AYU_MUTED, lw=1)
    ax.set_xlabel("actual")
    ax.set_ylabel("fitted")
    ax.set_title("Fitted against actual")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "ch43_lm_gam_correction.png")


# --------------------------------------------------------------------------- ch138
def _preem():
    return pd.read_csv(REPO / "_md" / "__data" / "preem.csv", parse_dates=["date"])


def fig_ch138() -> None:
    import py_bayes  # noqa: F401
    import py_parsnip as pp
    from py_workflows import workflow

    pr = _preem()
    train, test = pr.iloc[:-6], pr.iloc[-6:]
    formula = "target ~ new_sweet_sr_margin + mean_nwe_hsfo_crack_trade_month_lag1"
    sampling = dict(chains=4, draws=500, tune=500, progressbar=False, random_seed=3)
    preds = {}
    for label, priors in [
        ("default priors", {}),
        ("scaled priors", dict(prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)",
                                prior_sigma="half_cauchy(50)")),
    ]:
        spec = pp.linear_reg(engine="pymc").set_args(**priors, **sampling)
        fit = workflow().add_formula(formula).add_model(spec).fit(train)
        pred = fit.predict(test)[".pred"].to_numpy()
        preds[label] = pred
        print(f"ch138 {label}: test rmse {np.sqrt(np.mean((pred - test['target'].to_numpy()) ** 2)):.1f}")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    d = test["date"].dt.strftime("%Y-%m")
    ax.plot(d, test["target"].to_numpy(), color=ay.AYU_TEXT, marker="o", lw=2, label="actual")
    for (lab, p), col in zip(preds.items(), [C[4], C[1]]):
        rm = np.sqrt(np.mean((p - test["target"].to_numpy()) ** 2))
        ax.plot(d, p, color=col, marker="s", lw=1.6, label=f"{lab} (RMSE {rm:.1f})")
    ax.set_ylabel("target")
    ax.set_xlabel("held-out month")
    ax.set_title("Same model, two prior scales: the last 6 rows of preem")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, "ch138_default_vs_scaled_priors.png")


# --------------------------------------------------------------------------- ch139
def fig_ch139() -> None:
    import py_bayes  # noqa: F401
    import py_parsnip as pp

    pr = _preem()
    batch1, batch2 = pr.iloc[:40], pr.iloc[40:]
    spec = pp.linear_reg(engine="pymc").set_args(
        prior_coefs="normal(0, 50)", prior_intercept="normal(100, 100)", prior_sigma="half_cauchy(50)",
        chains=2, draws=400, tune=400, progressbar=False, random_seed=4)
    formula = "target ~ new_sweet_sr_margin"
    fit1 = spec.fit(batch1, formula)
    fit2 = fit1.update(batch2)
    full = spec.fit(pr, formula)
    grid = np.linspace(-2, 9, 400)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for (lab, f), col in zip([("first 40 rows", fit1), ("updated with 17 more", fit2),
                              ("full refit, 57 rows", full)], [C[2], C[1], C[0]]):
        c = f.extract_outputs()[1].set_index("term")
        mu, sd = float(c.loc["new_sweet_sr_margin", "estimate"]), float(c.loc["new_sweet_sr_margin", "std_error"])
        print(f"ch139 {lab}: slope {mu:.2f} sd {sd:.2f}")
        dens = np.exp(-0.5 * ((grid - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi))
        ax.plot(grid, dens, color=col, lw=2, label=f"{lab}: {mu:.2f} (sd {sd:.2f})")
        ax.fill_between(grid, dens, color=col, alpha=0.12)
    ax.set_xlabel("slope on new_sweet_sr_margin")
    ax.set_ylabel("density (normal summary of the posterior)")
    ax.set_title("Sequential update against a full refit")
    ax.legend(fontsize=9, frameon=False)
    fig.tight_layout()
    save(fig, "ch139_sequential_update_slope.png")


# --------------------------------------------------------------------------- ch140
def _vint140():
    from py_backtest import create_vintage_data

    rng = np.random.default_rng(140)
    dates = pd.date_range("2020-01-01", periods=48, freq="MS")
    x = 50 + np.cumsum(rng.normal(0, 1, 48))
    final = pd.DataFrame({"date": dates, "y": 10 + 0.8 * x + rng.normal(0, 2, 48), "x": x})
    return final, create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=140)


def fig_ch140() -> None:
    from py_backtest import VintageCV

    final, vint = _vint140()
    dates = list(pd.date_range("2020-01-01", periods=48, freq="MS"))
    pos = {d: i for i, d in enumerate(dates)}

    def folds(**kw):
        base = dict(initial=24, assess=3, outcome_col="y", future_predictors="persistence")
        base.update(kw)
        return VintageCV(vint, as_of_col="as_of_date", date_column="date", **base)

    cases = [("rolling (default)", {}), ("expanding=True", dict(expanding=True)),
             ("lag=2", dict(lag=2)), ("skip=3", dict(skip=3))]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
    for ax, (lab, kw) in zip(axes.ravel(), cases):
        cv = folds(**kw)
        for k, s in enumerate(cv):
            d = s.describe().iloc[0]
            a, b = pos[pd.Timestamp(d["train_start"])], pos[pd.Timestamp(d["train_end"])]
            c, e = pos[pd.Timestamp(d["test_start"])], pos[pd.Timestamp(d["test_end"])]
            ax.barh(k, b - a + 1, left=a, color=C[1], height=0.7, label="train" if k == 0 else None)
            ax.barh(k, e - c + 1, left=c, color=C[0], height=0.7, label="test" if k == 0 else None)
        ax.invert_yaxis()
        ax.set_title(f"{lab}: {len(cv)} folds", fontsize=10)
        ax.set_ylabel("fold")
    for ax in axes[1]:
        ax.set_xlabel("observation date index (monthly, 48 dates)")
    axes[0, 0].legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "ch140_vintagecv_fold_layouts.png")

    # revision fan
    v = vint.sort_values(["date", "as_of_date"]).copy()
    v["release"] = v.groupby("date").cumcount() + 1
    piv = v.pivot(index="date", columns="release", values="x")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.fill_between(piv.index, piv[1], piv[3], color=C[2], alpha=0.25, label="range between release 1 and 3")
    ax.plot(piv.index, piv[1], color=C[4], lw=1.2, label="release 1 (published on the date)")
    ax.plot(piv.index, piv[2], color=C[0], lw=1.2, label="release 2")
    ax.plot(piv.index, piv[3], color=C[1], lw=2, label="release 3 = final")
    print("ch140 mean |release1 - final| for x:", round(float((piv[1] - piv[3]).abs().mean()), 3))
    ax.set_xlabel("observation date")
    ax.set_ylabel("x as published")
    ax.set_title("One series, three releases")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "ch140_revision_fan.png")


# --------------------------------------------------------------------------- ch141
def fig_ch141() -> None:
    from py_backtest import VintageCV, create_vintage_data
    from py_parsnip import linear_reg, rand_forest
    from py_workflowsets import WorkflowSet
    from py_yardstick import metric_set, mae, r_squared, rmse

    rng = np.random.default_rng(141)
    n = 60
    dates = pd.date_range("2019-01-01", periods=n, freq="MS")
    x1 = 50 + np.cumsum(rng.normal(0, 1, n))
    x2 = rng.normal(0, 1, n)
    y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
    final = pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})
    vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=141)
    cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
                   outcome_col="y", future_predictors="persistence", expanding=True)
    ws = WorkflowSet.from_cross(preproc=["y ~ x1 + x2", "y ~ x1"],
                                models=[linear_reg(), rand_forest(trees=50).set_mode("regression")])
    res = ws.fit_backtests(cv, metrics=metric_set(rmse, mae, r_squared))
    m = res.collect_metrics()
    m = m[m["metric"] == "rmse"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    for (wid, g), col in zip(m.groupby("wflow_id"), C):
        g = g.sort_values("vintage_date")
        ax.plot(pd.to_datetime(g["vintage_date"]), g["value"], marker="o", color=col, lw=1.5, label=wid)
    ax.set_xlabel("vintage (forecast) date")
    ax.set_ylabel("RMSE on the 3-month test window")
    ax.set_title("Per-fold RMSE: the spread the mean hides")
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(axis="x", rotation=30)
    sd = m.groupby("wflow_id")["value"].agg(["mean", "std"]).round(2)
    print("ch141 fold RMSE mean/std:\n", sd.to_string())
    hm = res.compute_horizon_metrics()
    hm = hm[hm["metric"] == "rmse"]
    ax = axes[1]
    wids = list(hm["wflow_id"].unique())
    hs = sorted(hm["relative_horizon"].unique())
    w = 0.8 / len(wids)
    for i, (wid, col) in enumerate(zip(wids, C)):
        vals = [float(hm[(hm["wflow_id"] == wid) & (hm["relative_horizon"] == h)]["value"].iloc[0]) for h in hs]
        ax.bar(np.arange(len(hs)) + i * w, vals, width=w, color=col, label=wid)
        print("ch141 horizon rmse", wid, [round(v, 2) for v in vals])
    ax.set_xticks(np.arange(len(hs)) + 0.4 - w / 2)
    ax.set_xticklabels(hs)
    ax.set_ylabel("RMSE")
    ax.set_title("RMSE by horizon inside the fold")
    fig.tight_layout()
    save(fig, "ch141_fold_and_horizon_rmse.png")


# --------------------------------------------------------------------------- ch142
def fig_ch142() -> None:
    from py_backtest import VintageCV, create_vintage_data
    from py_parsnip import linear_reg, rand_forest
    from py_workflowsets import WorkflowSet
    from py_yardstick import metric_set, rmse, mae

    rng = np.random.default_rng(142)
    n = 72
    dates = pd.date_range("2018-01-01", periods=n, freq="MS")
    x1 = 50 + np.cumsum(rng.normal(0, 1, n))
    x2 = rng.normal(0, 1, n)
    y = 10 + 0.8 * x1 + 2 * x2 + rng.normal(0, 2, n)
    y[60:] += 8
    final = pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2})
    vint = create_vintage_data(final, date_column="date", n_revisions=3, revision_std=0.03, seed=142)
    cv = VintageCV(vint, as_of_col="as_of_date", date_column="date", initial=36, assess=3,
                   outcome_col="y", future_predictors="persistence", expanding=True)
    ws = WorkflowSet.from_cross(preproc=["y ~ x1 + x2"],
                                models=[linear_reg(), rand_forest(trees=50).set_mode("regression")])
    res = ws.fit_backtests(cv, metrics=metric_set(rmse, mae), keep_fits=True)
    m = res.collect_metrics()
    m = m[m["metric"] == "rmse"]
    rev = res.analyze_revision_magnitude(vintage_data=vint, as_of_col="as_of_date", date_column="date")

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    for (wid, g), col in zip(m.groupby("wflow_id"), [C[0], C[1]]):
        g = g.sort_values("vintage_date")
        ax.plot(pd.to_datetime(g["vintage_date"]), g["value"], marker="o", color=col, lw=1.6, label=wid)
    ax.axvline(dates[59], color=C[4], ls="--", lw=1)
    ax.text(dates[59], ax.get_ylim()[1], " level shift\n starts", color=C[4], fontsize=8, va="top")
    ax.set_xlabel("vintage (forecast) date")
    ax.set_ylabel("RMSE")
    ax.set_title("Fold RMSE, 12 expanding folds")
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.tick_params(axis="x", rotation=30)
    ax = axes[1]
    for (col_name, g), col in zip(rev.groupby("column"), [C[2], C[3], C[0]]):
        ax.hist(g["revision_pct"], bins=14, alpha=0.55, color=col, label=col_name)
    ax.axvline(0, color=ay.AYU_MUTED, lw=1)
    ax.set_xlabel("revision, % (final minus first release)")
    ax.set_ylabel("observation dates")
    ax.set_title("How far the data move after first publication")
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    save(fig, "ch142_fold_rmse_and_revisions.png")


if __name__ == "__main__":
    for fn in (fig_ch45, fig_ch43, fig_ch138, fig_ch139, fig_ch140, fig_ch141, fig_ch142):
        fn()
    print("done:", ", ".join(WRITTEN))
