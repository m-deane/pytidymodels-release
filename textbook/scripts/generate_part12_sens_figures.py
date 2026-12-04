#!/usr/bin/env python3
"""Regenerate the figures for the Part XII sensitivity chapters (63-69, 112-117).

    python textbook/scripts/generate_part12_sens_figures.py [OUT_DIR] [chapter ...]

Default OUT_DIR is textbook/textbook/images. Every figure is drawn from real
py_sensitivity / py_parsnip calls on the gasoil-crack scenario each chapter builds
(seed 3412). Nothing is invented: curves come from fit.sensitivity(), importances
from the result frames, comparisons from compare_sensitivity / WorkflowSet /
NestedWorkflowFit. Matplotlib with the Agg backend, dpi=150. Where the library
returns a plotly figure, the same data is redrawn in matplotlib from the result
frames (the plotly traces carry the same numbers).
"""

from __future__ import annotations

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

import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from py_parsnip import arima_reg, boost_tree, linear_reg, survival_reg  # noqa: E402
from py_sensitivity import SensitivityError, compare_sensitivity, h_statistic  # noqa: E402
from py_workflows import workflow  # noqa: E402
from textbook.ddods_styling_guide import comparison, flow_diagram, save as save_ddods  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = (
    "#1f6feb", "#e8710a", "#1a8f4c", "#c62828", "#6b7280", "#7b3fb5")
FEAT_COL = {"stocks": BLUE, "demand": ORANGE, "temp": RED, "freight": GREEN, "brent": PURPLE}
FEATS = ["stocks", "demand", "temp", "freight", "brent"]


def build_scenario() -> dict:
    """The scenario code block that opens each of chapters 63-69."""
    rng = np.random.default_rng(3412)
    n_weeks = 120
    hub = np.repeat(["nwe", "med", "usgc"], n_weeks)
    week = np.tile(pd.date_range("2023-01-02", periods=n_weeks, freq="W-MON"), 3)
    season = np.tile(np.cos(2 * np.pi * np.arange(n_weeks) / 52.0), 3)
    temp = 11.0 - 8.0 * season + rng.normal(0, 2.0, 3 * n_weeks)
    demand = 640.0 - 18.0 * temp + rng.normal(0, 25.0, 3 * n_weeks)
    stocks = 34.0 - 0.012 * (demand - 440.0) + rng.normal(0, 4.0, 3 * n_weeks)
    freight = rng.uniform(18.0, 42.0, 3 * n_weeks)
    brent = np.tile(82.0 + 8.0 * np.sin(np.arange(n_weeks) / 9.0) + rng.normal(0, 2.0, n_weeks), 3)
    hub_gap = pd.Series(hub).map({"nwe": 0.0, "med": -1.5, "usgc": 1.0}).to_numpy()
    crack = (4.0 + 0.025 * demand - 0.20 * (stocks - 34.0) + 0.06 * freight + 0.08 * brent
             + 0.08 * np.clip(34.0 - stocks, 0, None) * np.clip(12.0 - temp, 0, None)
             + hub_gap + rng.normal(0, 1.0, 3 * n_weeks))
    gasoil = pd.DataFrame({"hub": hub, "week": week, "crack": crack, "temp": temp,
                           "demand": demand, "stocks": stocks, "freight": freight, "brent": brent})
    cutoff = pd.Timestamp("2024-08-12")
    train, test = gasoil[gasoil["week"] < cutoff], gasoil[gasoil["week"] >= cutoff]
    formula = "crack ~ temp + demand + stocks + freight + brent"
    lin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(train)
    gbm_spec = boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1).set_mode("regression")
    gbm_fit = workflow().add_formula(formula).add_model(gbm_spec).fit(train)
    return dict(gasoil=gasoil, train=train, test=test, formula=formula, cutoff=cutoff,
                lin_fit=lin_fit, gbm_fit=gbm_fit)


def chapter_34_state() -> dict:
    """Names the later cells of chapter 34 expect. Each cell reloads this so it runs alone."""
    state = build_scenario()
    test = state["test"]
    state["lin_pfi"] = state["lin_fit"].sensitivity(test, method="pfi")
    state["gbm_pfi"] = state["gbm_fit"].sensitivity(test, method="pfi")
    state["np"] = np
    state["pd"] = pd
    state["SensitivityError"] = SensitivityError
    return state


def _style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25)


def _save(fig, out: Path, name: str, written: list):
    fig.tight_layout()
    fig.savefig(out / name, dpi=DPI)
    plt.close(fig)
    written.append(name)


# --------------------------------------------------------------------------
# Chapter 63
# --------------------------------------------------------------------------
def build_ch63(S, out, written):
    gbm, lin, test, train = S["gbm_fit"], S["lin_fit"], S["test"], S["train"]
    # 1. PDP vs ALE (6 points / 6 bins, as in the chapter)
    ale = gbm.sensitivity(test, method="ale", variables=["demand", "stocks"], n_bins=6)
    pdp = gbm.sensitivity(test, method="pdp", variables=["demand", "stocks"],
                          grid_resolution=6, perturb="baked")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    units = {"demand": "gasoil demand (kb/d)", "stocks": "distillate stocks (days of cover)"}
    for ax, f in zip(axes, ["demand", "stocks"]):
        p = pdp.curves[pdp.curves["feature"] == f]
        a = ale.curves[ale.curves["feature"] == f]
        ax.plot(p["feature_value"], p["effect"], "o-", color=ORANGE, label="PDP (6 grid points)")
        ax.plot(a["feature_value"], a["effect"], "s-", color=BLUE, label="ALE (6 bins)")
        ax.axhline(0, color=GREY, lw=0.8)
        if f == "demand":
            ax.axvline(590, color=RED, ls="--", lw=1)
            ax.text(592, ax.get_ylim()[0] + 0.3, "training weeks above\n590 kb/d: all cold",
                    color=RED, fontsize=8)
        _style(ax, units[f], "centred effect on crack ($/bbl)", f"Boosted fit: {f}")
        ax.legend(fontsize=8)
    _save(fig, out, "ch63_pdp_vs_ale.png", written)

    # 2. ICE stocks, cold vs warm weeks
    ice = gbm.sensitivity(test, method="ice", variables=["stocks"], sample_size=len(test),
                          grid_resolution=10, perturb="baked")
    tt = test.reset_index(drop=True)
    cold = (tt["temp"] < 5).to_numpy()
    span = ice.curves.groupby("observation_id")["effect"].agg(lambda e: e.max() - e.min())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    for oid, g in ice.curves.groupby("observation_id"):
        ax.plot(g["feature_value"], g["effect"], color=BLUE if cold[int(oid)] else ORANGE,
                alpha=0.25, lw=0.8)
    for flag, col, lab in [(True, BLUE, "cold weeks (temp < 5 C), n=40"),
                           (False, ORANGE, "other weeks, n=68")]:
        ids = np.where(cold == flag)[0]
        m = ice.curves[ice.curves["observation_id"].isin(ids)].groupby("feature_value")["effect"].mean()
        ax.plot(m.index, m.values, color=col, lw=2.6, label=lab)
    _style(ax, "distillate stocks (days of cover)", "centred ICE effect ($/bbl)",
           "ICE curves for stocks, one per test week")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.scatter(tt["temp"], span.reindex(range(len(tt))), c=np.where(cold, BLUE, ORANGE), s=22)
    r = np.corrcoef(span, tt["temp"])[0, 1]
    _style(ax, "air temperature (deg C)", "swing across stocks grid ($/bbl)",
           f"Colder weeks swing more (r = {r:.3f})")
    _save(fig, out, "ch63_ice_cold_vs_warm.png", written)

    # 3. importance depends on grid / bins
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    feats = ["stocks", "demand", "temp"]
    gs = [6, 10, 20, 50]
    bs = [6, 10, 20]
    pi = {f: [] for f in feats}
    for g in gs:
        r_ = gbm.sensitivity(test, method="pdp", variables=feats, grid_resolution=g, perturb="baked")
        s = r_.scores.set_index("feature")["importance"]
        for f in feats:
            pi[f].append(s[f])
    ai = {f: [] for f in feats}
    for b in bs:
        r_ = gbm.sensitivity(test, method="ale", variables=feats, n_bins=b)
        s = r_.scores.set_index("feature")["importance"]
        for f in feats:
            ai[f].append(s[f])
    for f in feats:
        axes[0].plot(gs, pi[f], "o-", color=FEAT_COL[f], label=f)
        axes[1].plot(bs, ai[f], "o-", color=FEAT_COL[f], label=f)
    _style(axes[0], "PDP grid_resolution (points)", "importance ($/bbl)", "PDP importance vs grid size")
    _style(axes[1], "ALE n_bins", "importance ($/bbl)", "ALE importance vs bin count")
    axes[0].set_xscale("log")
    axes[0].set_xticks(gs)
    axes[0].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axes[0].set_xticklabels([str(g) for g in gs])
    axes[1].set_xticks(bs)
    axes[0].legend(fontsize=8)
    _save(fig, out, "ch63_importance_vs_settings.png", written)


# --------------------------------------------------------------------------
# Chapter 64
# --------------------------------------------------------------------------
def build_ch64(S, out, written):
    gbm, lin, test, train, formula = S["gbm_fit"], S["lin_fit"], S["test"], S["train"], S["formula"]
    oat = {n: f.sensitivity(test, method="oat", perturb="baked") for n, f in
           [("linear", lin), ("boosted", gbm)]}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, (n, r) in zip(axes, oat.items()):
        grid = r.curves.pivot(index="feature_value", columns="feature", values="effect")
        for f in FEATS:
            ax.plot(grid.index * 100, grid[f], "o-", ms=3.5, color=FEAT_COL[f], label=f)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.axvline(0, color=GREY, lw=0.8)
        _style(ax, "shock to the input (%)", "change in mean predicted crack ($/bbl)",
               f"OAT sweep, {n} fit")
    axes[0].legend(fontsize=8, ncol=2)
    _save(fig, out, "ch64_oat_curves.png", written)

    # tornado
    tor = {n: f.sensitivity(test, method="tornado", perturb="baked") for n, f in
           [("linear", lin), ("boosted", gbm)]}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharex=True)
    for ax, (n, r) in zip(axes, tor.items()):
        sides = r.curves.pivot(index="feature", columns="feature_value", values="effect")
        gap = r.scores.set_index("feature")["importance"]
        order = gap.sort_values().index
        y = np.arange(len(order))
        ax.barh(y, sides.loc[order, -0.1], color=BLUE, label="inputs -10%")
        ax.barh(y, sides.loc[order, 0.1], color=ORANGE, label="inputs +10%")
        ax.set_yticks(y)
        ax.set_yticklabels(order)
        ax.axvline(0, color="black", lw=0.8)
        _style(ax, "change in mean predicted crack ($/bbl)", "", f"Tornado, {n} fit (+-10%)")
        if n == "boosted":
            i = list(order).index("brent")
            ax.annotate("72 of 108 shocked rows fall below\nthe training minimum of Brent",
                        xy=(sides.loc["brent", -0.1], i), xytext=(0.25, i - 1.35),
                        fontsize=7.5, color=RED, arrowprops=dict(arrowstyle="->", color=RED))
    axes[0].legend(fontsize=8, loc="lower right")
    _save(fig, out, "ch64_tornado.png", written)

    # kelvin vs celsius
    train_k = train.assign(temp=train["temp"] + 273.15)
    test_k = test.assign(temp=test["temp"] + 273.15)
    lin_k = workflow().add_formula(formula).add_model(linear_reg()).fit(train_k)
    res = {}
    for unit, f, d in [("deg C", lin, test), ("kelvin", lin_k, test_k)]:
        for stype, pct in [("proportional", 0.10), ("sd", 0.5)]:
            t = f.sensitivity(d, method="tornado", variables=["temp", "stocks"], shock_type=stype,
                              shock_pct=pct, perturb="baked")
            res[(unit, stype)] = t.scores.set_index("feature")["importance"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=False)
    for ax, (stype, ttl) in zip(axes, [("proportional", "Proportional +-10% shock"),
                                       ("sd", "Standard-deviation shock (+-0.5 sd)")]):
        w = 0.36
        for k, (unit, col) in enumerate([("deg C", BLUE), ("kelvin", ORANGE)]):
            vals = [res[(unit, stype)][f] for f in ["stocks", "temp"]]
            bars = ax.bar(np.arange(2) + (k - 0.5) * w, vals, w, color=col, label=f"temp in {unit}")
            for b_, v in zip(bars, vals):
                ax.text(b_.get_x() + b_.get_width() / 2, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(range(2))
        ax.set_xticklabels(["stocks", "temp"])
        _style(ax, "input", "tornado gap ($/bbl)", ttl)
        ax.legend(fontsize=8)
    _save(fig, out, "ch64_units_matter.png", written)

    # winter vs all-weeks elasticity
    winter = test[test["temp"] < 4]
    el_all = gbm.sensitivity(test, method="elasticity", perturb="baked").scores.set_index("feature")["sign_elasticity"]
    el_w = gbm.sensitivity(winter, method="elasticity", perturb="baked").scores.set_index("feature")["sign_elasticity"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    order = ["stocks", "demand", "brent", "freight", "temp"]
    x = np.arange(len(order))
    ax.bar(x - 0.2, el_all[order], 0.4, color=GREY, label="all 108 test weeks")
    ax.bar(x + 0.2, el_w[order], 0.4, color=BLUE, label=f"{len(winter)} winter weeks (temp < 4 C)")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(order)
    _style(ax, "input", "elasticity (% change in crack per 1% change)",
           "Boosted fit: winter rows as data give the tight-stocks answer")
    ax.legend(fontsize=8)
    _save(fig, out, "ch64_winter_elasticity.png", written)


# --------------------------------------------------------------------------
# Chapter 65
# --------------------------------------------------------------------------
def build_ch65(S, out, written):
    gbm, lin, test = S["gbm_fit"], S["lin_fit"], S["test"]
    m = {n: f.sensitivity(test, method="morris", perturb="baked") for n, f in
         [("linear", lin), ("boosted", gbm)]}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharex=True, sharey=True)
    for ax, (n, r) in zip(axes, m.items()):
        s = r.scores
        ax.plot([0, 9], [0, 9], "--", color=GREY, lw=1, label="sigma = mu*")
        for k_, (_, row) in enumerate(s.iterrows()):
            ax.scatter(row["mu_star"], row["sigma"], s=60, color=FEAT_COL[row["feature"]], zorder=3)
            ax.annotate(row["feature"], (row["mu_star"], row["sigma"]), xytext=(5, 6 + 14 * (k_ % 2)),
                        textcoords="offset points", fontsize=9)
        _style(ax, "mu* (mean absolute elementary effect, $/bbl)", "sigma (spread of effects, $/bbl)",
               f"Morris screen, {n} fit")
        ax.set_xlim(-0.3, 9.5)
        ax.set_ylim(-0.3, 9.5)
        ax.legend(fontsize=8, loc="upper left")
    _save(fig, out, "ch65_morris_scatter.png", written)

    # seed stability
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, n_traj in zip(axes, [10, 40]):
        runs = {}
        for seed in [1, 2, 3, 4, 5]:
            res = gbm.sensitivity(test, method="morris", perturb="baked",
                                  n_trajectories=n_traj, random_state=seed)
            runs[seed] = res.scores.set_index("feature")["mu_star"]
        tab = pd.DataFrame(runs)
        n_eval = res.metadata["n_samples_evaluated"]
        for i, f in enumerate(FEATS):
            ax.scatter([i] * 5, tab.loc[f], color=FEAT_COL[f], s=28, alpha=0.85)
            ax.hlines(tab.loc[f].mean(), i - 0.25, i + 0.25, color="black", lw=1.5)
        ax.set_xticks(range(len(FEATS)))
        ax.set_xticklabels(FEATS)
        _style(ax, "input", "mu* ($/bbl)", f"{n_traj} trajectories ({n_eval} evaluations), 5 seeds")
    axes[0].text(0.02, 0.02, "dots: seeds 1-5; bar: mean", transform=axes[0].transAxes, fontsize=8)
    _save(fig, out, "ch65_morris_seed_stability.png", written)


# --------------------------------------------------------------------------
# Chapter 66
# --------------------------------------------------------------------------
def build_ch66(S, out, written):
    gbm, test = S["gbm_fit"], S["test"]
    pairs = [("stocks", "temp"), ("freight", "brent")]
    pdp_gbm = gbm.sensitivity(test, method="pdp_2d", pairs=pairs)
    ale5 = gbm.sensitivity(test, method="ale_2d", pairs=[("stocks", "temp")], n_bins=5)

    def grid(res, pair, value):
        c = res.curves[res.curves["feature"] == pair] if "feature" in res.curves else res.curves
        return c.pivot(index="feature_value_2", columns="feature_value", values=value)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    g = grid(pdp_gbm, "stocks:temp", "effect")
    im = axes[0].pcolormesh(g.columns, g.index, g.to_numpy(), cmap="RdBu_r", shading="nearest",
                            vmin=-np.abs(g.to_numpy()).max(), vmax=np.abs(g.to_numpy()).max())
    fig.colorbar(im, ax=axes[0], label="interaction effect ($/bbl)")
    _style(axes[0], "stocks (days of cover)", "temp (deg C)", "pdp_2d, 20 x 20 grid (main effects removed)")
    g = grid(ale5, "stocks:temp", "effect")
    n = grid(ale5, "stocks:temp", "n_samples")
    im = axes[1].pcolormesh(range(g.shape[1]), range(g.shape[0]), g.to_numpy(), cmap="RdBu_r",
                            shading="nearest", vmin=-1.7, vmax=1.7)
    fig.colorbar(im, ax=axes[1], label="ALE interaction ($/bbl)")
    axes[1].set_xticks(range(g.shape[1]))
    axes[1].set_xticklabels([f"{v:.1f}" for v in g.columns])
    axes[1].set_yticks(range(g.shape[0]))
    axes[1].set_yticklabels([f"{v:.1f}" for v in g.index])
    _style(axes[1], "stocks bin centre (days of cover)", "temp bin centre (deg C)", "ale_2d, 5 x 5 bins")
    im = axes[2].pcolormesh(range(n.shape[1]), range(n.shape[0]), n.to_numpy(), cmap="Greys",
                            shading="nearest")
    fig.colorbar(im, ax=axes[2], label="test weeks in cell")
    for i in range(n.shape[0]):
        for j in range(n.shape[1]):
            axes[2].text(j, i, int(n.to_numpy()[i, j]), ha="center", va="center", fontsize=9,
                         color="white" if n.to_numpy()[i, j] > 6 else "black")
    axes[2].set_xticks(range(n.shape[1]))
    axes[2].set_xticklabels([f"{v:.1f}" for v in n.columns])
    axes[2].set_yticks(range(n.shape[0]))
    axes[2].set_yticklabels([f"{v:.1f}" for v in n.index])
    _style(axes[2], "stocks bin centre (days of cover)", "temp bin centre (deg C)",
           "Rows behind each ALE cell")
    axes[0].grid(False); axes[1].grid(False); axes[2].grid(False)
    _save(fig, out, "ch66_interaction_surfaces.png", written)

    # scan + H comparison
    scan = gbm.sensitivity(test, method="ale_2d", n_bins=5).scores.sort_values("importance")
    h = h_statistic(gbm, test, pairs)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    floor = scan.set_index("feature").loc["freight:brent", "importance"]
    cols = [BLUE if f in ("stocks:temp", "temp:stocks") else (RED if f == "freight:brent" else GREY)
            for f in scan["feature"]]
    ax.barh(scan["feature"], scan["importance"], color=cols)
    ax.axvline(floor, color=RED, ls="--", lw=1.2)
    ax.text(floor + 0.02, 0.2, "null-pair floor\n(freight:brent)", color=RED, fontsize=8)
    _style(ax, "ale_2d importance, 5 bins ($/bbl)", "", "All 10 pairs, ranked against the null pair")
    ax = axes[1]
    labs = ["stocks:temp", "freight:brent"]
    x = np.arange(2)
    ax2 = ax.twinx()
    ax.bar(x - 0.2, h["h_squared"], 0.4, color=ORANGE, label="H squared (left)")
    ax2.bar(x + 0.2, np.sqrt(h["interaction_variance"]), 0.4, color=BLUE, label="interaction sd, $/bbl (right)")
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_ylabel("H squared"); ax2.set_ylabel("interaction sd ($/bbl)")
    ax.set_ylim(0, 0.06); ax2.set_ylim(0, 0.6)
    ax.set_title("H squared ties; the $/bbl scale separates", fontsize=10)
    hl, ll = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(hl + h2, ll + l2, fontsize=8, loc="upper right")
    _save(fig, out, "ch66_pair_scan_and_h.png", written)


# --------------------------------------------------------------------------
# Chapter 67
# --------------------------------------------------------------------------
def build_ch67(S, out, written):
    from py_rsample import time_series_cv
    from py_sensitivity import importance_over_resamples

    gbm, lin, test, gasoil, formula = S["gbm_fit"], S["lin_fit"], S["test"], S["gasoil"], S["formula"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9), sharex=True)
    for ax, (n, f) in zip(axes, [("linear", lin), ("boosted", gbm)]):
        ci = f.sensitivity(test, method="pfi").confidence_intervals().set_index("feature")
        ci = ci.sort_values("importance")
        y = np.arange(len(ci))
        ax.errorbar(ci["importance"], y, xerr=[ci["importance"] - ci["ci_lower"], ci["ci_upper"] - ci["importance"]],
                    fmt="o", color=BLUE, capsize=3)
        ax.set_yticks(y); ax.set_yticklabels(ci.index)
        _style(ax, "PFI importance (drop in R squared), 95% interval", "", f"{n} fit, 10 shuffles")
    _save(fig, out, "ch67_pfi_intervals.png", written)

    nwe = gasoil[gasoil["hub"] == "nwe"].drop(columns="hub").reset_index(drop=True)
    folds = time_series_cv(nwe, date_column="week", initial=60, assess=12, slice_limit=5)
    gbm_wf = (workflow().add_formula(formula).add_model(
        boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1).set_mode("regression")))
    lin_wf = workflow().add_formula(formula).add_model(linear_reg())
    st = {"linear": importance_over_resamples(lin_wf, folds, method="pfi"),
          "boosted": importance_over_resamples(gbm_wf, folds, method="pfi")}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (n, r) in zip(axes, st.items()):
        d = r.detail.copy()
        d["end"] = pd.to_datetime(d["window_end"])
        for f in FEATS:
            g = d[d["variable"] == f].sort_values("end")
            ax.plot(g["end"], g["importance"], "o-", color=FEAT_COL[f], label=f)
        ax.axhline(0, color=GREY, lw=0.8)
        _style(ax, "end of assessment window", "PFI importance (R squared)", f"{n} workflow, refitted per window")
        ax.tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)
    _save(fig, out, "ch67_importance_over_windows.png", written)

    # single-fit shuffle sd vs across-window sd, boosted
    single = gbm.sensitivity(test, method="pfi").scores.set_index("feature")["importance_std"]
    across = st["boosted"].summary.set_index("variable")["sd"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    x = np.arange(len(FEATS))
    ax.bar(x - 0.2, [single[f] for f in FEATS], 0.4, color=GREY, label="shuffle noise (one fit, importance_std)")
    ax.bar(x + 0.2, [across[f] for f in FEATS], 0.4, color=BLUE, label="spread across 5 refitted windows (sd)")
    ax.set_xticks(x); ax.set_xticklabels(FEATS)
    _style(ax, "input", "spread of PFI importance (R squared)", "Boosted fit: the interval leaves out refit variation")
    ax.legend(fontsize=8)
    _save(fig, out, "ch67_noise_vs_window_spread.png", written)


# --------------------------------------------------------------------------
# Chapter 68
# --------------------------------------------------------------------------
def build_ch68(S, out, written):
    from py_workflowsets import WorkflowSet

    gbm, lin, test, train, formula = S["gbm_fit"], S["lin_fit"], S["test"], S["train"], S["formula"]
    cmp = compare_sensitivity({"linear": lin, "boosted": gbm}, test, method="pfi")
    sc = cmp.scores
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(FEATS))
    for k, (mid, col) in enumerate([("linear", BLUE), ("boosted", ORANGE), ("__aggregate__", GREY)]):
        s = sc[sc["model_id"] == mid].set_index("feature")
        ax.bar(x + (k - 1) * 0.27, [s.loc[f, "importance"] for f in FEATS], 0.27, color=col,
               yerr=[s.loc[f, "importance_std"] for f in FEATS], capsize=2,
               label="mean of the two (aggregate)" if mid == "__aggregate__" else mid)
    ax.set_xticks(x); ax.set_xticklabels(FEATS)
    _style(ax, "input", "PFI importance (drop in R squared)",
           "Same test rows, two fits: the top two swap places")
    ax.legend(fontsize=8)
    _save(fig, out, "ch68_pfi_two_fits.png", written)

    # formulas x models
    formula_no_temp = "crack ~ demand + stocks + freight + brent"
    wfs = WorkflowSet.from_cross(
        formulas=[formula, formula_no_temp],
        models=[linear_reg(), boost_tree(trees=300, tree_depth=3, learn_rate=0.05, seed=1).set_mode("regression")])
    ws = wfs.sensitivity(train, test, method="pfi")
    wide = ws.scores.pivot(index="feature", columns="model_id", values="importance")
    ids = [("formula_1_linear_reg", "with temp, linear", BLUE), ("formula_2_linear_reg", "no temp, linear", "#8ab4f8"),
           ("formula_1_boost_tree", "with temp, boosted", ORANGE), ("formula_2_boost_tree", "no temp, boosted", "#f6b97a")]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for k, (cid, lab, col) in enumerate(ids):
        ax.bar(x + (k - 1.5) * 0.2, [wide.loc[f, cid] if not np.isnan(wide.loc[f, cid]) else 0 for f in FEATS],
               0.2, color=col, label=lab)
    ax.set_xticks(x); ax.set_xticklabels(FEATS)
    ax.annotate("temp absent from\nthe no-temp formulas", xy=(2, 0.02), xytext=(2.2, 0.35), fontsize=8, color=RED,
                arrowprops=dict(arrowstyle="->", color=RED))
    _style(ax, "input", "PFI importance (drop in R squared)",
           "Dropping temp hands its credit to demand (same data, same accuracy)")
    ax.legend(fontsize=8)
    _save(fig, out, "ch68_formula_changes_credit.png", written)

    # per hub
    nfit = (workflow().add_formula(formula).add_model(linear_reg())
            .fit_nested(train, group_col="hub", per_group_prep=False))
    hub = nfit.sensitivity(test, method="pfi").scores.pivot(index="feature", columns="group", values="importance")
    hubs = ["nwe", "med", "usgc"]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for k, (h_, col) in enumerate(zip(hubs, [BLUE, ORANGE, GREEN])):
        ax.bar(x + (k - 1) * 0.27, [hub.loc[f, h_] for f in FEATS], 0.27, color=col, label=h_)
    ax.set_xticks(x); ax.set_xticklabels(FEATS)
    _style(ax, "input", "PFI importance (drop in R squared)", "One linear fit per hub, each scored on its own 36 test weeks")
    ax.legend(fontsize=8, title="hub")
    _save(fig, out, "ch68_pfi_per_hub.png", written)


# --------------------------------------------------------------------------
# Chapter 69
# --------------------------------------------------------------------------
def build_ch69(S, out, written):
    gbm, lin, test = S["gbm_fit"], S["lin_fit"], S["test"]
    train = S["train"]

    def gen(df):
        return (4.0 + 0.025 * df["demand"] - 0.20 * (df["stocks"] - 34.0) + 0.06 * df["freight"]
                + 0.08 * df["brent"]
                + 0.08 * np.clip(34.0 - df["stocks"], 0, None) * np.clip(12.0 - df["temp"], 0, None)).mean()

    temps = [0.0, 6.0, 12.0, 18.0]
    rows = [(t, gen(test.assign(temp=t)), lin.predict(test.assign(temp=t))[".pred"].mean(),
             gbm.predict(test.assign(temp=t))[".pred"].mean()) for t in temps]
    d = pd.DataFrame(rows, columns=["t", "gen", "lin", "gbm"])
    cold = test.assign(temp=test["temp"] - 5.0)
    snap = cold.assign(demand=cold["demand"] + 18.0 * 5.0, stocks=cold["stocks"] - 0.012 * 18.0 * 5.0)
    g0 = gen(test)
    held = {"generator": gen(cold) - g0, "linear": lin.predict(cold)[".pred"].mean() - lin.predict(test)[".pred"].mean(),
            "boosted": gbm.predict(cold)[".pred"].mean() - gbm.predict(test)[".pred"].mean()}
    linked = {"generator": gen(snap) - g0, "linear": lin.predict(snap)[".pred"].mean() - lin.predict(test)[".pred"].mean(),
              "boosted": gbm.predict(snap)[".pred"].mean() - gbm.predict(test)[".pred"].mean()}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(d["t"], d["gen"], "o-", color="black", lw=2, label="generator (noise-free)")
    ax.plot(d["t"], d["lin"], "s--", color=BLUE, label="linear fit")
    ax.plot(d["t"], d["gbm"], "^--", color=ORANGE, label="boosted fit")
    _style(ax, "temp set on every test week (deg C)", "mean crack ($/bbl)", "Temp moved alone (4 levels)")
    ax.legend(fontsize=8)
    ax = axes[1]
    names = ["generator", "linear", "boosted"]
    x = np.arange(3)
    ax.bar(x - 0.2, [held[n] for n in names], 0.4, color=GREY, label="5 deg C colder, demand and stocks held")
    ax.bar(x + 0.2, [linked[n] for n in names], 0.4, color=BLUE, label="cold snap: demand and stocks move with temp")
    for xi, n in zip(x, names):
        ax.text(xi - 0.2, held[n], f"{held[n]:.2f}", ha="center", va="bottom", fontsize=8)
        ax.text(xi + 0.2, linked[n], f"{linked[n]:.2f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(names)
    ax.set_ylim(0, 4.6)
    _style(ax, "", "change in mean crack ($/bbl)", "One-input shock vs linked market move")
    ax.legend(fontsize=7.5, loc="upper left")
    _save(fig, out, "ch69_held_vs_linked.png", written)


def _small_pair():
    rng = np.random.default_rng(0)
    n = 80
    x1 = rng.normal(size=n)
    x2 = 0.95 * x1 + rng.normal(scale=0.15, size=n)
    y = 2.0 * x1 - 0.3 * x2 + rng.normal(scale=0.4, size=n)
    data = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
    train, test = data.iloc[:60], data.iloc[60:]
    fit = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg()).fit(train)
    return test, fit


def build_ch112(S, out, written):
    fig = comparison(
        [
            {"title": "One row", "kicker": "SHAP", "body": "explain()\nper prediction", "color": "lavender"},
            {"title": "A ranking", "kicker": "PFI", "body": "held-out rows\ndrop in R squared", "color": "blue"},
            {"title": "Many inputs", "kicker": "Morris", "body": "mu star\nand sigma", "color": "amber"},
            {"title": "A 10% shock", "kicker": "Tornado", "body": "one desk question\nin the prediction's units", "color": "mint"},
        ],
        title="Match the question to the method",
    )
    save_ddods(fig, "ch112_which_method", out, formats=("png",))
    written.append("ch112_which_method.png")

    test, fit = _small_pair()
    pfi = fit.sensitivity(test, method="pfi", n_repeats=4)
    oat = fit.sensitivity(test, method="oat", shock_grid=[-0.2, 0.0, 0.2])
    ci = pfi.confidence_intervals()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, frame, title, ylab in (
        (axes[0], ci, "PFI: t interval over 4 shuffles", "drop in R squared"),
        (axes[1], oat.scores, "OAT: spread along the shock grid", "largest |move| in y"),
    ):
        y = np.arange(len(frame))
        ax.barh(y, frame["importance"], color=[BLUE, ORANGE], height=0.55)
        if title.startswith("PFI"):
            ax.errorbar(
                frame["importance"], y,
                xerr=[frame["importance"] - frame["ci_lower"], frame["ci_upper"] - frame["importance"]],
                fmt="none", ecolor="black", capsize=3,
            )
        ax.set_yticks(y)
        ax.set_yticklabels(frame["feature"])
        _style(ax, ylab, "", title)
    _save(fig, out, "ch112_pfi_interval_vs_oat_spread.png", written)


def build_ch113(S, out, written):
    test, _fit = _small_pair()
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    ax.scatter(test["x1"], test["x2"], c=BLUE, s=28)
    r = float(test["x1"].corr(test["x2"]))
    _style(ax, "x1", "x2", f"20 test rows, correlation {r:.3f}")
    _save(fig, out, "ch113_correlated_pair.png", written)


def _vintage():
    from py_backtest import VintageCV, create_vintage_data
    from py_workflowsets import WorkflowSet

    rng = np.random.default_rng(1)
    n = 60
    x1 = rng.normal(size=n) * 5 + 50
    x2 = rng.normal(size=n) * 5 + 50
    base = pd.DataFrame({
        "date": pd.date_range("2020-01-01", periods=n, freq="MS"),
        "x1": x1,
        "x2": x2,
        "y": 2 * x1 + 0.1 * x2 + rng.normal(size=n),
    })
    vd = create_vintage_data(base, "date", n_revisions=3, seed=0)
    cv = VintageCV(
        vd, "as_of_date", "date", initial="24 months", assess="3 months",
        skip="6 months", future_predictors="first_release", outcome_col="y",
    )
    wfs = WorkflowSet.from_workflows(
        [workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))],
        ids=["lm"],
    )
    kept = wfs.fit_backtests(cv, keep_fits=True)
    return base, kept


def build_ch114(S, out, written):
    _base, kept = _vintage()
    imp = kept.sensitivity(method="pfi", wflow_id="lm", n_repeats=5)
    imp = imp[imp["metric"] == "importance"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for feature, color in (("x1", BLUE), ("x2", ORANGE)):
        rows = imp[imp["feature"] == feature].sort_values("fold_idx")
        ax.plot(rows["vintage_date"], rows["value"], "o-", color=color, label=feature)
    _style(ax, "vintage date", "PFI importance (drop in R squared)", "Stored fits, 4 vintages")
    ax.legend()
    fig.autofmt_xdate()
    _save(fig, out, "ch114_vintage_importance.png", written)


def build_ch115(S, out, written):
    from lifelines.datasets import load_rossi

    rossi = load_rossi()
    rossi["noise"] = np.random.default_rng(0).normal(size=len(rossi))
    sfit = survival_reg().fit(rossi, "Surv(week, arrest) ~ fin + age + prio + noise")
    tor = sfit.sensitivity(method="tornado", data=rossi, target="week", shock_pct=0.10)
    order = ["age", "prio", "fin", "noise"]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    y = np.arange(len(order))
    for shock, color, label in ((-0.1, ORANGE, "-10%"), (0.1, BLUE, "+10%")):
        effects = []
        for feature in order:
            row = tor.curves[(tor.curves["feature"] == feature) & (np.isclose(tor.curves["feature_value"], shock))]
            effects.append(float(row["effect"].iloc[0]))
        ax.barh(y + (0.18 if shock > 0 else -0.18), effects, height=0.32, color=color, label=label)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    _style(ax, "change in expected survival time (weeks)", "", "Rossi model, ±10% shocks")
    ax.legend()
    _save(fig, out, "ch115_survival_tornado.png", written)


def build_ch116(S, out, written):
    fig = flow_diagram(
        [
            {"label": "WorkflowFit", "sub": "fit on train", "color": "blue"},
            {"label": "sensitivity", "sub": "caveats=False", "color": "amber"},
            {"label": "ModelStory", "sub": "method=permutation", "color": "mint"},
        ],
        title="The story calls the same PFI",
    )
    save_ddods(fig, "ch116_story_calls_pfi", out, formats=("png",))
    written.append("ch116_story_calls_pfi.png")


def build_ch117(S, out, written):
    gbm, test = S["gbm_fit"], S["test"]
    winter = test[test["temp"] < 4]
    tor = gbm.sensitivity(winter, method="tornado", shock_pct=0.10)
    order = ["stocks", "demand", "brent", "freight", "temp"]
    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    y = np.arange(len(order))
    for shock, color, label in ((-0.1, ORANGE, "-10%"), (0.1, BLUE, "+10%")):
        effects = []
        for feature in order:
            row = tor.curves[(tor.curves["feature"] == feature) & (np.isclose(tor.curves["feature_value"], shock))]
            effects.append(float(row["effect"].iloc[0]))
        ax.barh(y + (0.18 if shock > 0 else -0.18), effects, height=0.32, color=color, label=label)
    ax.axvline(0, color=GREY, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    _style(ax, "change in mean predicted crack ($/bbl)", "", "28 winter weeks, boosted fit")
    ax.legend()
    _save(fig, out, "ch117_winter_tornado.png", written)


BUILDERS = {"63": build_ch63, "64": build_ch64, "65": build_ch65, "66": build_ch66,
            "67": build_ch67, "68": build_ch68, "69": build_ch69,
            "112": build_ch112, "113": build_ch113, "114": build_ch114,
            "115": build_ch115, "116": build_ch116, "117": build_ch117}


def build_all(out_dir: Path = DEFAULT_OUT, chapters=None) -> list[str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    S = build_scenario()
    written: list[str] = []
    for ch in (chapters or list(BUILDERS)):
        BUILDERS[ch](S, out_dir, written)
    return written


if __name__ == "__main__":
    args = sys.argv[1:]
    out = Path(args[0]) if args and not args[0].isdigit() else DEFAULT_OUT
    chs = [a for a in args if a.isdigit()] or None
    for name in build_all(out, chs):
        print("wrote", name)
