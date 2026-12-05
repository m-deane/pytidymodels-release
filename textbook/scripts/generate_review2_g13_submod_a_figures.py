#!/usr/bin/env python3
"""Figures for the submodule chapters 37 and 170-180 (review 2, group g13_submod_a).

    python textbook/scripts/generate_review2_g13_submod_a_figures.py

Every plotted quantity is computed by the library on the bundled refinery_margins and
airpassengers files or on seeded synthetic data. Run from anywhere.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
C = ay.CYCLE
MUTED, TEXT = ay.AYU_MUTED, ay.AYU_TEXT

REFINERY = REPO / "_md" / "__data" / "refinery_margins.csv"
AIR = REPO / "react-dashboard" / "backend" / "sample_data" / "airpassengers.csv"


def save(fig, name):
    path = IMAGES / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.name, path.exists())


def refinery():
    return pd.read_csv(REFINERY, parse_dates=["date"])


def fig_ch173():
    from py_recipes import recipe

    df = refinery()[["date", "country", "refinery_kbd", "brent"]]
    train = df[df["date"] < "2018-01-01"].reset_index(drop=True)
    g = recipe("refinery_kbd ~ brent", train).step_lag(["refinery_kbd"], lags=[1], group_by="country").prep(train).bake(train)
    p = recipe("refinery_kbd ~ brent", train).step_lag(["refinery_kbd"], lags=[1]).prep(train).bake(train)
    idx = list(range(0, 12))   # the file is date-major: Jan 2006 for every country, then Feb 2006, ...
    x = np.arange(len(idx))
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.plot(x, train.loc[idx, "refinery_kbd"], "o-", color=C[0], label="refinery_kbd (actual)")
    ax.plot(x, p.loc[idx, "refinery_kbd_lag_1"], "s--", color=C[4], label="lag 1, no group_by")
    ax.plot(x, g.loc[idx, "refinery_kbd_lag_1"], "^--", color=C[1], label="lag 1, group_by='country'")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{train.loc[i, 'country'][:3]}\n{train.loc[i, 'date']:%y-%m}" for i in idx], fontsize=8)
    ax.set_ylabel("refinery_kbd")
    ax.set_title("Rows are stacked by date, so a lag without group_by reads a different country")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "ch173_lag_group_by.png")


def fig_ch174():
    from py_rsample import analysis, assessment, time_series_cv, vfold_cv

    ger = refinery().query("country == 'Germany'").reset_index(drop=True)
    cv = time_series_cv(ger, date_column="date", initial="8 years", assess="12 months", skip="12 months")
    vf = vfold_cv(ger, v=5, seed=1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
    for ax, folds, title in [(axes[0], cv.splits, "time_series_cv (expanding window)"), (axes[1], vf.splits, "vfold_cv (random folds)")]:
        for i, s in enumerate(folds):
            a, b = analysis(s)["date"], assessment(s)["date"]
            ax.scatter(a, [i] * len(a), marker="|", s=40, color=C[3], alpha=0.8, label="analysis" if i == 0 else None)
            ax.scatter(b, [i] * len(b), marker="|", s=40, color=C[0], label="assessment" if i == 0 else None)
        ax.set_yticks(range(len(folds)))
        ax.set_yticklabels([f"fold {i + 1}" for i in range(len(folds))])
        ax.invert_yaxis()
        ax.set_title(title, fontsize=10)
    axes[0].legend(loc="upper center", bbox_to_anchor=(1.1, -0.08), ncol=2, fontsize=8, frameon=False)
    fig.suptitle("Where each row sits in each fold (Germany, monthly, 192 rows)", y=1.02)
    save(fig, "ch174_fold_layout.png")


def fig_ch172():
    from py_parsnip import exp_smoothing

    ap = pd.read_csv(AIR, parse_dates=["date"])
    tr, te = ap.iloc[:132], ap.iloc[132:]
    fit = exp_smoothing(seasonal_period=12, trend="additive", season="multiplicative").fit(tr, "passengers ~ date").evaluate(te)
    ci = fit.predict(te, type="conf_int")
    d = te["date"].values
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(tr["date"], tr["passengers"], color=MUTED, label="train")
    ax.plot(te["date"], te["passengers"], color=C[0], label="test (actual)")
    ax.plot(d, ci[".pred"].values, color=C[1], label="forecast (.pred)")
    ax.fill_between(d, ci[".pred_lower"].values, ci[".pred_upper"].values, color=C[1], alpha=0.25, label=".pred_lower to .pred_upper")
    ax.set_ylabel("passengers (thousands)")
    ax.set_title("exp_smoothing on the raw path: point forecast and interval")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "ch172_exp_smoothing_interval.png")


def fig_ch175():
    from py_parsnip import linear_reg
    from py_workflows import workflow

    ger = refinery().query("country == 'Germany'").reset_index(drop=True)
    tr, te = ger[ger["date"] < "2018-01-01"], ger[ger["date"] >= "2018-01-01"]
    fit = workflow().add_formula("refinery_kbd ~ brent + wti").add_model(linear_reg().set_engine("sklearn")).fit(tr)
    ci = fit.conformal_predict(te, alpha=0.1)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(te["date"].values, te["refinery_kbd"].values, "o-", ms=3, color=C[0], label="actual")
    ax.plot(te["date"].values, ci[".pred"].values, color=C[1], label=".pred")
    ax.fill_between(te["date"].values, ci[".pred_lower"].values, ci[".pred_upper"].values, color=C[1], alpha=0.25, label="90% conformal interval")
    inside = ((te["refinery_kbd"].values >= ci[".pred_lower"].values) & (te["refinery_kbd"].values <= ci[".pred_upper"].values)).mean()
    ax.set_title(f"conformal_predict(alpha=0.1) on Germany's 48 test months: {inside:.0%} of actuals inside")
    ax.set_ylabel("refinery_kbd")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=3, fontsize=8, frameon=False)
    save(fig, "ch175_conformal_band.png")


def fig_ch176():
    from py_parsnip import linear_reg, rand_forest
    from py_rsample import time_series_cv
    from py_workflowsets import WorkflowSet

    ger = refinery().query("country == 'Germany'").reset_index(drop=True)
    y = "brent_cracking_nw_europe"
    pre = {"core": f"{y} ~ brent + dubai + wti",
           "plus": f"{y} ~ brent + dubai + wti + urals_cracking_nw_europe + es_sider_cracking_med"}
    mods = {"lm": linear_reg().set_engine("sklearn"), "rf": rand_forest(trees=50, min_n=5).set_engine("sklearn").set_mode("regression")}
    res = WorkflowSet.from_cross(preproc=pre, models=mods).fit_resamples(
        time_series_cv(ger, date_column="date", initial="8 years", assess="12 months", skip="12 months"))
    par = res.pareto({"rmse": "minimize", "r_squared": "maximize"})
    m = res.collect_metrics().query("metric == 'rmse'").set_index("wflow_id").loc[par["wflow_id"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.barh(par["wflow_id"], m["mean"].values, xerr=m["std"].values, color=C[3], ecolor=MUTED)
    ax.invert_yaxis()
    ax.set_xlabel("RMSE, mean +/- std over 4 slices")
    ax.set_title("rank_results ordering", fontsize=10)
    ax = axes[1]
    for _, r in par.iterrows():
        ax.scatter(r["rmse"], r["r_squared"], s=90, color=C[0] if r["pareto_rank"] == 0 else C[4], zorder=3)
        ax.annotate(f"{r['wflow_id']} (rank {int(r['pareto_rank'])})", (r["rmse"], r["r_squared"]), xytext=(6, 6), textcoords="offset points", fontsize=8)
    ax.set_xlabel("RMSE (minimise)")
    ax.set_ylabel("R squared (maximise)")
    ax.set_title("pareto(): non-dominated front is rank 0", fontsize=10)
    ax.set_xlim(0.4, 3.4)
    fig.suptitle("Four workflows on Germany's brent_cracking_nw_europe, expanding-window folds", y=1.02)
    save(fig, "ch176_workflow_ranking.png")


def fig_ch178():
    from py_parsnip import linear_reg
    from py_rsample import vfold_cv
    from py_tune import grid_regular, tune, tune_grid
    from py_workflows import workflow
    from py_yardstick import metric_set, rmse

    rng = np.random.default_rng(178)
    n = 240
    x = pd.DataFrame(rng.normal(size=(n, 6)), columns=["demand", "temp", "freight", "n1", "n2", "n3"])
    df = x.assign(spread=2 + 1.5 * x["demand"] - x["temp"] + 0.5 * x["freight"] + rng.normal(0, 1, n))
    wf = workflow().add_formula("spread ~ .").add_model(linear_reg(penalty=tune(), mixture=tune()).set_engine("sklearn"))
    pi = {"penalty": {"range": (0.001, 1.0), "trans": "log"}, "mixture": {"range": (0.0, 1.0)}}
    res = tune_grid(wf, vfold_cv(df, v=5, seed=1), grid=grid_regular(pi, levels=4), metrics=metric_set(rmse), param_info=pi)
    sb = res.show_best("rmse", n=16)
    pivot = sb.pivot_table(index="mixture", columns="penalty", values="mean")
    best = res.select_best("rmse")
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(pivot.values, origin="lower", aspect="auto", cmap=ay.AYU_HEAT)
    ax.set_xticks(range(pivot.shape[1]))
    ax.set_xticklabels([f"{c:g}" for c in pivot.columns])
    ax.set_yticks(range(pivot.shape[0]))
    ax.set_yticklabels([f"{r:.2f}" for r in pivot.index])
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            ax.text(j, i, f"{pivot.values[i, j]:.3f}", ha="center", va="center", fontsize=8, color="#0F1626" if pivot.values[i, j] > np.nanmedian(pivot.values) else TEXT)
    bj = list(pivot.columns).index(min(pivot.columns, key=lambda c: abs(c - best["penalty"])))
    bi = list(pivot.index).index(min(pivot.index, key=lambda c: abs(c - best["mixture"])))
    ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, ec=C[1], lw=2.5))
    ax.set_xlabel("penalty (log grid)")
    ax.set_ylabel("mixture")
    ax.set_title("Mean 5-fold RMSE over the 4 x 4 grid; outline = select_best", fontsize=10)
    fig.colorbar(im, ax=ax, label="RMSE")
    save(fig, "ch178_tune_grid_surface.png")


def fig_ch179():
    from py_interpret import partial_effects
    from py_parsnip import gen_additive_mod, rand_forest

    rng = np.random.default_rng(179)
    n = 300
    df = pd.DataFrame({"temp": rng.normal(size=n), "wind": rng.normal(size=n), "noise": rng.normal(size=n)})
    df["load"] = 3 * df["temp"] + 2 * np.sin(2 * df["wind"]) + rng.normal(0, 0.5, n)
    gam = gen_additive_mod().set_engine("pygam").set_mode("regression").fit(df, "load ~ temp + wind + noise")
    rf = rand_forest(trees=50, min_n=5).set_engine("sklearn").set_mode("regression").fit(df, "load ~ temp + wind + noise")
    g = partial_effects(gam, feature="wind", grid_resolution=50)
    r = partial_effects(rf, feature="wind", grid_resolution=50)
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.linspace(g["x_grid"].min(), g["x_grid"].max(), 200)
    ax.plot(xs, 2 * np.sin(2 * xs), color=MUTED, ls=":", label="true effect 2 sin(2 wind)")
    ax.plot(g["x_grid"], g["y_effect"] - g["y_effect"].mean(), color=C[1], label="GAM smooth (gam_smooth)")
    ax.plot(r["x_grid"], r["y_effect"] - r["y_effect"].mean(), color=C[0], label="random forest PDP (pdp)")
    ax.plot(df["wind"], np.full(n, ax.get_ylim()[0]), "|", color=MUTED, alpha=0.4)
    ax.set_xlabel("wind")
    ax.set_ylabel("effect on load (each curve centred)")
    ax.set_title("partial_effects: GAM smooth versus forest PDP (synthetic, seed 179)")
    ax.legend(fontsize=8)
    save(fig, "ch179_partial_effects.png")


if __name__ == "__main__":
    for f in (fig_ch172, fig_ch173, fig_ch174, fig_ch175, fig_ch176, fig_ch178, fig_ch179):
        f()
