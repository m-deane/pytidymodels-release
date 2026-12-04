#!/usr/bin/env python3
"""Regenerate the figures for the Part X signals chapters (51-55 and 76-78).

    python textbook/scripts/generate_part10_signals_figures.py [OUT_DIR] [CHAPTER ...]

Default OUT_DIR is textbook/textbook/images. Every figure is drawn from real
py_signals code. The script executes each chapter's own python blocks (stdout
suppressed) so the data, panels and fitted objects are exactly the ones the
chapter prints, then plots from those objects. Nothing is invented. Matplotlib
with the Agg backend, dpi=150, fixed seeds (the chapters' own).

Chapter 55 needs no pymc: its Beta-Binomial posteriors are closed form.
Chapter 77's figures are the library's own matplotlib backend output.
"""

from __future__ import annotations

import contextlib
import io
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
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
CHAPTERS = REPO_ROOT / "textbook" / "textbook" / "chapters"
DPI = 150

BLUE = "#1f6feb"
ORANGE = "#e8710a"
GREEN = "#2a9d4b"
RED = "#c8362f"
GREY = "#6b7280"
PURPLE = "#7c4dbd"


def run_chapter(num: str) -> dict:
    """Execute every python block of chapter `num` and return its namespace."""
    path = next(CHAPTERS.glob(f"{num}-*.md"))
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(), re.S)
    ns: dict = {"__name__": "__main__"}
    for i, block in enumerate(blocks):
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(block, f"ch{num}_block{i}", "exec"), ns)
    plt.close("all")
    return ns


def style() -> None:
    matplotlib.rcdefaults()
    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titlesize": 11,
            "figure.dpi": 100,
        }
    )


def save(fig, out: Path, name: str) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.png"
    fig.savefig(p, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return p


def mean_by_horizon(panel, col="divergence"):
    return panel.to_dataframe().groupby("relative_horizon")[col].mean()


# --------------------------------------------------------------------------
# Chapter 51
# --------------------------------------------------------------------------
def figs_51(out: Path) -> dict:
    style()
    ns = run_chapter("51")
    panel, cohorts = ns["panel"], ns["cohorts"]
    df = panel.to_dataframe()

    # 1. fair value vs forward and divergence for the September 2023 delivery
    t = df[df["target_period"] == "2023-09"].sort_values("observation_date")
    settle = cohorts["2023-09"].realized_settlement
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2, 1.2]})
    a1.plot(t["observation_date"], t["fundamental_value"], color=BLUE, lw=1.4, label="Fundamental value")
    a1.plot(t["observation_date"], t["forward_value"], color=ORANGE, lw=1.4, label="Forward price")
    a1.axhline(settle, color=GREY, ls="--", lw=1, label=f"Realised settlement ({settle:.1f})")
    a1.set_ylabel("Price (synthetic units)")
    a1.set_title("Delivery month 2023-09: fair value, forward and settlement")
    a1.legend(loc="best", fontsize=8)
    a2.fill_between(t["observation_date"], t["divergence"], 0, where=t["divergence"] >= 0,
                    color=GREEN, alpha=0.35, label="Model above market")
    a2.fill_between(t["observation_date"], t["divergence"], 0, where=t["divergence"] < 0,
                    color=RED, alpha=0.35, label="Model below market")
    a2.plot(t["observation_date"], t["divergence"], color="black", lw=0.8)
    a2.axhline(0, color="black", lw=0.8)
    a2.set_ylabel("Divergence\n(fundamental - forward)")
    a2.set_xlabel("Observation date")
    a2.legend(loc="best", fontsize=8)
    fig.autofmt_xdate()
    p1 = save(fig, out, "ch51_fair_vs_forward_divergence")

    # 2. cohort paths by horizon: all complete cohorts, the Sept 2023 cohort, the mean
    done = df.groupby("target_period")["settlement_value"].apply(lambda s: s.notna().any())
    complete = set(done[done].index)
    g = df[df["target_period"].isin(complete)].groupby(["target_period", "relative_horizon"])["divergence"].mean().unstack()
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for tp, row in g.iterrows():
        ax.plot(row.index, row.values, color=GREY, alpha=0.25, lw=0.8)
    ax.plot(g.columns, g.loc["2023-09"].values, color=ORANGE, lw=2, marker="o", label="2023-09 cohort")
    ax.plot(g.columns, g.mean().values, color=BLUE, lw=2.2, marker="s", label=f"Mean of {len(g)} complete cohorts")
    ax.plot([], [], color=GREY, alpha=0.5, label="Individual cohorts")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.invert_xaxis()
    ax.set_xlabel("Relative horizon (months to delivery; 0 = delivery month)")
    ax.set_ylabel("Mean divergence (price units)")
    ax.set_title("Cohorts: each delivery month followed toward settlement")
    ax.legend(fontsize=8)
    p2 = save(fig, out, "ch51_cohort_paths")

    # 3. Two series, one target month. The grey tick is the average as_cohorts refuses.
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.bar(["Brent", "WTI"], [1.0, 9.0], color=[BLUE, ORANGE], width=0.55)
    ax.axhline(5.0, color=GREY, ls="--", lw=1.4, label="Pooled average, 5")
    ax.set_ylabel("February divergence")
    ax.set_title("One target month, two series")
    ax.legend(fontsize=8)
    p3 = save(fig, out, "ch51_one_series_per_cohort")
    return {
        "ch51_fair_vs_forward_divergence": p1,
        "ch51_cohort_paths": p2,
        "ch51_one_series_per_cohort": p3,
    }


# --------------------------------------------------------------------------
# Chapter 52
# --------------------------------------------------------------------------
def figs_52(out: Path) -> dict:
    from py_signals.analysis import optimal_timing, test_stability, walk_forward_test

    style()
    ns = run_chapter("52")
    panel, panel_future, panels = ns["panel"], ns["panel_future"], ns["panels"]
    cut = pd.Timestamp("2023-06-30")
    res = {}

    # 1. point-in-time check
    a = panel.to_dataframe()
    b = panel_future.to_dataframe()
    a = a[a["target_period"] == "2023-09"].set_index("observation_date")["divergence"].sort_index()
    b = b[b["target_period"] == "2023-09"].set_index("observation_date")["divergence"].sort_index()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(a.index, a.values, color=BLUE, lw=2.4, label="Original panel")
    ax.plot(b.index, b.values, color=ORANGE, lw=1.4, ls="--", label="Panel with later rows altered")
    ax.axvline(cut, color=RED, ls=":", lw=1.5)
    ax.text(cut, ax.get_ylim()[1], " as-of 2023-06-30", color=RED, va="top", ha="left", fontsize=9)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Observation date")
    ax.set_ylabel("Divergence (price units)")
    ax.set_title("Point-in-time check, delivery 2023-09: the curves match up to the cut-off")
    ax.legend(loc="upper left", fontsize=8)
    fig.autofmt_xdate()
    res["ch52_point_in_time_check"] = save(fig, out, "ch52_point_in_time_check")

    # 2. mean divergence by horizon and timing hit rate for both panels
    colors = {0.0: GREEN, 3.0: PURPLE}
    labels = {0.0: "view_k = 0 (no view)", 3.0: "view_k = 3 (with view)"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2))
    for k, p in panels.items():
        m = mean_by_horizon(p)
        a1.plot(m.index, m.values, marker="o", color=colors[k], label=labels[k])
        tm = optimal_timing(p, objective="convergence_ratio", min_observations=5).to_dataframe()
        tm = tm.assign(h=tm["horizon_label"].str[2:].astype(int)).sort_values("h")
        a2.plot(tm["h"], tm["hit_rate"], marker="s", color=colors[k], label=labels[k])
    a1.axhline(0, color="black", lw=0.8)
    a1.invert_xaxis()
    a1.set_xlabel("Relative horizon (months to delivery)")
    a1.set_ylabel("Mean divergence (price units)")
    a1.set_title("The forward premium shows up with no view at all")
    a1.legend(fontsize=8)
    a2.invert_xaxis()
    a2.set_ylim(0.3, 1.05)
    a2.axhline(0.5, color=GREY, ls="--", lw=1)
    a2.set_xlabel("Entry horizon (months to delivery)")
    a2.set_ylabel("Hit rate of entry (share converging)")
    a2.set_title("optimal_timing hit rate by entry horizon")
    a2.legend(fontsize=8)
    res["ch52_horizon_premium_and_timing"] = save(fig, out, "ch52_horizon_premium_and_timing")

    # 3. walk-forward: hit rate vs base rate by training window
    rows = []
    for k, p in panels.items():
        for w in (756, 400):
            wf = walk_forward_test(p, train_window=w, test_window=63)
            rows.append((k, w, wf.details["hit_rate"], wf.details["base_rate_positive"], wf.p_value))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    for ax, k in zip(axes, (0.0, 3.0)):
        sub = [r for r in rows if r[0] == k]
        x = np.arange(len(sub))
        ax.bar(x - 0.18, [r[2] for r in sub], 0.36, color=BLUE, label="Hit rate")
        ax.bar(x + 0.18, [r[3] for r in sub], 0.36, color=GREY, label="Base rate (positive)")
        for xi, r in zip(x, sub):
            ax.text(xi, max(r[2], r[3]) + 0.02, ("p<0.001" if r[4] < 0.001 else f"p={r[4]:.3f}"), ha="center", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"train {r[1]} dates" for r in sub])
        ax.set_title(labels[k])
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("Rate (share of test observations)")
    axes[1].legend(fontsize=8, loc="upper right")
    fig.suptitle("Walk-forward verdict depends on the training window", y=1.02)
    res["ch52_walk_forward_windows"] = save(fig, out, "ch52_walk_forward_windows")

    # 4. stability: mean divergence per observation date with a straight-line fit
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4), sharey=True)
    for ax, (k, p) in zip(axes, panels.items()):
        d = p.to_dataframe().groupby("observation_date")["divergence"].mean()
        x = np.arange(len(d))
        coef = np.polyfit(x, d.values, 1)
        s = test_stability(p)
        ax.plot(d.index, d.values, color=colors[k], lw=0.9, label="Mean divergence per date")
        ax.plot(d.index, np.polyval(coef, x), color="black", ls="--", lw=1.2, label="Straight-line fit")
        ax.set_title(f"{labels[k]}\nCUSUM statistic {s.statistic:.2f} (5% critical {s.details['critical_5pct']})")
        ax.set_xlabel("Observation date")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Mean divergence (price units)")
    fig.autofmt_xdate()
    res["ch52_stability_level"] = save(fig, out, "ch52_stability_level")
    return res


# --------------------------------------------------------------------------
# Chapter 53
# --------------------------------------------------------------------------
def figs_53(out: Path) -> dict:
    from py_signals.analysis import expected_convergence

    style()
    ns = run_chapter("53")
    panel, cohorts, gas_panel = ns["panel"], ns["cohorts"], ns["gas_panel"]
    res = {}

    path = cohorts.filter_complete().mean_path()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(path["relative_horizon"], path["mean_divergence"], "o-", color=BLUE, label="Mean divergence")
    ax.fill_between(path["relative_horizon"], path["mean_divergence"] - path["std_divergence"],
                    path["mean_divergence"] + path["std_divergence"], color=BLUE, alpha=0.2,
                    label="Plus or minus one standard deviation")
    ax.axhline(0, color="black", lw=0.8, ls="--")
    ax.invert_xaxis()
    ax.set_xlabel("Relative horizon (months to delivery)")
    ax.set_ylabel("Mean divergence ($/bbl)")
    ax.set_title("Mean convergence path, synthetic refinery panel (42 complete cohorts)")
    ax.legend(fontsize=8)
    res["ch53_mean_convergence_path"] = save(fig, out, "ch53_mean_convergence_path")

    sc = cohorts["2023-07"]
    hs = sorted(sc.horizons, reverse=True)
    vals = [sc.divergence_at_horizon(h) for h in hs]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.bar([f"M+{h}" for h in hs], vals, color=[GREEN if v >= 0 else RED for v in vals])
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Entry horizon (months to delivery)")
    ax.set_ylabel("Divergence ($/bbl)")
    ax.set_title(f"July 2023 cohort: settled at {sc.realized_settlement:.2f} $/bbl, "
                 f"compression rate {sc.compression_rate():.2f}")
    res["ch53_july2023_cohort"] = save(fig, out, "ch53_july2023_cohort")

    est = {h: expected_convergence(panel, entry_horizon=h) for h in (3, 4, 5, 6)}
    hh = list(est)
    pt = np.array([est[h].point_estimate for h in hh])
    lo = np.array([est[h].ci_lower for h in hh])
    hi = np.array([est[h].ci_upper for h in hh])
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.9))
    a1.errorbar(hh, pt, yerr=[pt - lo, hi - pt], fmt="o", color=BLUE, capsize=5, lw=1.6)
    a1.set_xticks(hh)
    a1.set_xticklabels([f"M+{h}" for h in hh])
    a1.set_xlabel("Entry horizon")
    a1.set_ylabel("Expected convergence ($/bbl)")
    a1.set_title("Point estimate and 90% interval (n=42 each)")
    a2.bar([f"M+{h}" for h in hh], [est[h].historical_success_rate for h in hh], color=ORANGE)
    a2.axhline(0.5, color=GREY, ls="--", lw=1)
    a2.set_ylim(0, 1)
    a2.set_xlabel("Entry horizon")
    a2.set_ylabel("Historical success rate")
    a2.set_title("Share of cohorts that converged")
    res["ch53_expected_convergence"] = save(fig, out, "ch53_expected_convergence")

    g = gas_panel.to_dataframe()
    g = g[g["relative_horizon"] == 3].copy()
    g["month"] = g["target_period"].str[5:].astype(int)
    m = g.groupby("month")[["fundamental_value", "forward_value", "divergence"]].mean()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
    a1.plot(m.index, m["fundamental_value"], "o-", color=BLUE, label="Fundamental value")
    a1.plot(m.index, m["forward_value"], "s-", color=ORANGE, label="Forward price")
    a1.set_ylabel("Mean price at M+3 ($/MMBtu)")
    a1.set_title("Natural gas, M+3: seasonal fair value against a forward that changes shape")
    a1.legend(fontsize=8)
    a2.bar(m.index, m["divergence"], color=[GREEN if v >= 0 else RED for v in m["divergence"]])
    a2.axhline(0, color="black", lw=0.8)
    a2.set_ylabel("Mean divergence ($/MMBtu)")
    a2.set_xlabel("Delivery calendar month")
    a2.set_xticks(range(1, 13))
    res["ch53_gas_seasonal_curve"] = save(fig, out, "ch53_gas_seasonal_curve")
    return res


# --------------------------------------------------------------------------
# Chapter 54
# --------------------------------------------------------------------------
def figs_54(out: Path) -> dict:
    from py_signals.analysis import analyze_convergence

    style()
    ns = run_chapter("54")
    res = {}

    ch = analyze_convergence(ns["corn_cohorts"]).compare_horizons().sort_values("horizon", ascending=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    a1.bar([f"M+{h}" for h in ch["horizon"]], ch["std_divergence"], color=BLUE)
    a1.set_xlabel("Horizon")
    a1.set_ylabel("Std of divergence ($/bu)")
    a1.set_title("Corn: spread of the gap narrows toward delivery")
    c = ch.dropna(subset=["directional_consistency"])
    a2.bar([f"M+{h}" for h in c["horizon"]], c["directional_consistency"], color=ORANGE)
    a2.axhline(0.5, color=GREY, ls="--", lw=1, label="Coin toss")
    a2.set_ylim(0, 1)
    a2.set_xlabel("Horizon")
    a2.set_ylabel("Directional consistency")
    a2.set_title("Share of steps that moved toward zero")
    a2.legend(fontsize=8)
    res["ch54_corn_convergence"] = save(fig, out, "ch54_corn_convergence")

    m4 = ns["m4"].dropna(subset=["divergence_zscore"])
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    a1.plot(ns["m4"]["observation_date"], ns["m4"]["divergence"], color=BLUE, marker="o", ms=3, lw=1)
    a1.axhline(0, color="black", lw=0.8)
    a1.set_ylabel("Divergence ($/t)")
    a1.set_title("Copper, M+4: raw divergence and its 24-observation rolling z-score")
    a2.plot(m4["observation_date"], m4["divergence_zscore"], color=PURPLE, marker="o", ms=3, lw=1)
    for y in (-2, 2):
        a2.axhline(y, color=RED, ls="--", lw=1)
    a2.axhline(0, color="black", lw=0.8)
    a2.set_ylabel("Z-score")
    a2.set_xlabel("Observation date")
    fig.autofmt_xdate()
    res["ch54_copper_zscore"] = save(fig, out, "ch54_copper_zscore")

    r = ns["psv_rows"].copy()
    r["month"] = r["observation_date"].dt.to_period("M").dt.to_timestamp()
    mm = r.groupby("month")[["fundamental_value", "forward_value", "divergence"]].mean()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8.5, 5.8), sharex=True, gridspec_kw={"height_ratios": [2, 1.2]})
    a1.plot(mm.index, mm["fundamental_value"], color=BLUE, label="Fundamental value")
    a1.plot(mm.index, mm["forward_value"], color=ORANGE, label="Forward spread")
    a1.set_ylabel("PSV-TTF spread (EUR/MWh)")
    a1.set_title("PSV-TTF: the forward spread reacts to the 2022 crisis, the model only partly")
    a1.legend(fontsize=8)
    a2.plot(mm.index, mm["divergence"], color="black", lw=1)
    a2.fill_between(mm.index, mm["divergence"], 0, where=mm["divergence"] < 0, color=RED, alpha=0.35)
    a2.fill_between(mm.index, mm["divergence"], 0, where=mm["divergence"] >= 0, color=GREEN, alpha=0.35)
    a2.axhline(0, color="black", lw=0.8)
    a2.set_ylabel("Mean divergence (EUR/MWh)")
    a2.set_xlabel("Observation month")
    fig.autofmt_xdate()
    res["ch54_psvttf_crisis"] = save(fig, out, "ch54_psvttf_crisis")
    return res


# --------------------------------------------------------------------------
# Chapter 55
# --------------------------------------------------------------------------
def figs_55(out: Path) -> dict:
    from py_signals import DivergencePanel
    from py_signals.analysis.bayesian import posterior_convergence_probability

    style()
    ns = run_chapter("55")
    conv, conv_df, early, late = ns["conv"], ns["conv_df"], ns["early"], ns["late"]
    res = {}

    hs = list(range(1, 7))
    posts = [posterior_convergence_probability(conv, horizon=h) for h in hs]
    mean = np.array([p.mean for p in posts])
    ci = np.array([p.credible_interval(0.90) for p in posts])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(hs, mean, yerr=[mean - ci[:, 0], ci[:, 1] - mean], fmt="o", color=BLUE, capsize=5, lw=1.6)
    ax.axhline(0.5, color=GREY, ls="--", lw=1, label="Rate = 0.5")
    ax.set_xticks(hs)
    ax.set_xticklabels([f"M+{h}" for h in hs])
    ax.set_ylim(0, 1)
    ax.set_xlabel("Entry horizon")
    ax.set_ylabel("Posterior convergence probability")
    ax.set_title("Beta-Binomial posterior by horizon (mean and 90% interval, n=54)")
    ax.legend(fontsize=8)
    res["ch55_posterior_by_horizon"] = save(fig, out, "ch55_posterior_by_horizon")

    x = np.linspace(0, 1, 400)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for label, sub, col in (("early (pre-shift), n=30", early, GREEN),
                            ("late (post-shift), n=24", late, RED),
                            ("pooled, n=54", conv, GREY)):
        p = posterior_convergence_probability(sub, horizon=3)
        ax.plot(x, stats.beta.pdf(x, p.alpha, p.beta_param), color=col, lw=2,
                label=f"{label}: mean {p.mean:.2f}")
    ax.set_xlabel("Convergence rate at M+3")
    ax.set_ylabel("Posterior density")
    ax.set_title("A regime change: the pooled posterior describes neither regime")
    ax.legend(fontsize=8)
    res["ch55_regime_posteriors"] = save(fig, out, "ch55_regime_posteriors")

    targets = sorted(conv_df["target_period"].unique())
    ns_list = list(range(5, 55))
    mm, lo, hi = [], [], []
    for n in ns_list:
        sub = DivergencePanel(conv_df[conv_df["target_period"].isin(targets[:n])])
        p = posterior_convergence_probability(sub, horizon=3)
        a, b = p.credible_interval(0.90)
        mm.append(p.mean)
        lo.append(a)
        hi.append(b)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.fill_between(ns_list, lo, hi, color=BLUE, alpha=0.25, label="90% credible interval")
    ax.plot(ns_list, mm, color=BLUE, lw=2, label="Posterior mean")
    ax.axvline(30, color=RED, ls=":", lw=1.4, label="Regime switch (cohort 30)")
    ax.set_ylim(0, 1)
    ax.set_xlabel("Settled cohorts used (time order)")
    ax.set_ylabel("Convergence probability at M+3")
    ax.set_title("The interval tightens as cohorts settle, and moves when the regime does")
    ax.legend(fontsize=8)
    res["ch55_posterior_tightening"] = save(fig, out, "ch55_posterior_tightening")

    build_panel = ns["build_panel"]
    cfgs = {"Energy": dict(base_price=65.0, noise_scale=3.0, bias=2.0),
            "Metals": dict(base_price=2800.0, noise_scale=80.0, bias=120.0)}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))
    for name, col in (("Energy", BLUE), ("Metals", ORANGE)):
        p = build_panel("2021-01-01", "2024-12-31", seed=42, **cfgs[name])
        raw = p.to_dataframe()["divergence"]
        z = p.z_score(window=52).to_dataframe()["divergence_zscore"].dropna()
        ax = axes[0] if name == "Energy" else axes[1]
        ax.hist(raw, bins=30, color=col, alpha=0.8)
        ax.set_title(f"{name}: raw divergence")
        ax.set_xlabel("Divergence (price units)")
        axes[2].hist(z, bins=30, color=col, alpha=0.55, label=name)
    axes[0].set_ylabel("Rows")
    axes[2].set_title("Both after z_score(window=52)")
    axes[2].set_xlabel("Z-score")
    axes[2].legend(fontsize=8)
    res["ch55_zscore_common_scale"] = save(fig, out, "ch55_zscore_common_scale")
    return res


# --------------------------------------------------------------------------
# Chapter 76
# --------------------------------------------------------------------------
def figs_76(out: Path) -> dict:
    style()
    ns = run_chapter("76")
    res_, dec, sbh = ns["res"], ns["dec"], ns["score_by_horizon"]
    res = {}

    a, b = sbh(res_.panel), sbh(dec.panel)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(a["h"], a["ic"], "o-", color=BLUE, label="Constant predictors")
    a1.plot(b["h"], b["ic"], "s-", color=ORANGE, label="Decaying predictors")
    a1.axhline(0, color="black", lw=0.8)
    a1.set_xlabel("Horizon (months ahead)")
    a1.set_ylabel("signal_ic (Spearman)")
    a1.set_title("Rank correlation of gap and later forward move")
    a1.legend(fontsize=8)
    a2.plot(a["h"], a["hit"], "o-", color=BLUE, label="Constant predictors")
    a2.plot(b["h"], b["hit"], "s-", color=ORANGE, label="Decaying predictors")
    a2.axhline(0.5, color=GREY, ls="--", lw=1)
    se = a["hit_se"]
    a2.fill_between(a["h"], 0.5 - se, 0.5 + se, color=GREY, alpha=0.2, label="Coin toss +/- 1 SE")
    a2.set_ylim(0.35, 0.85)
    a2.set_xlabel("Horizon (months ahead)")
    a2.set_ylabel("convergence_hit_rate")
    a2.set_title("Share of months the forward moved toward the model")
    a2.legend(fontsize=8)
    res["ch76_ic_hit_by_horizon"] = save(fig, out, "ch76_ic_hit_by_horizon")

    d = res_.panel.to_dataframe()
    g = d.groupby("relative_horizon")["divergence"].agg(["mean", "std", "count"])
    g["se"] = g["std"] / np.sqrt(g["count"])
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.errorbar(g.index, g["mean"], yerr=g["se"], fmt="o-", color=BLUE, capsize=4, label="Mean +/- 1 naive standard error (rows overlap)")
    ax.plot(g.index, -0.8 * g.index, color=ORANGE, ls="--", label="Forward premium in the generator (-0.8 per month)")
    ax.axhline(0, color="black", lw=0.8)
    ax.invert_xaxis()
    ax.set_xlabel("Relative horizon (months to delivery)")
    ax.set_ylabel("Divergence (USD/t)")
    ax.set_title("The gap deepens with horizon: a premium, not a view")
    ax.legend(fontsize=8)
    res["ch76_mean_divergence_by_horizon"] = save(fig, out, "ch76_mean_divergence_by_horizon")

    return res


# --------------------------------------------------------------------------
# Chapter 77 (library plots, matplotlib backend)
# --------------------------------------------------------------------------
def figs_77(out: Path) -> dict:
    from py_signals.analysis import analyze_convergence, convergence_by_quantile, posterior_convergence_probability
    from py_signals.visualization import (
        plot_convergence_by_quantile, plot_convergence_outcomes, plot_divergence_timeseries,
        plot_funnel, reset_config, set_config,
    )

    ns = run_chapter("77")
    reset_config()
    set_config(default_backend="matplotlib")
    panel = ns["panel"]
    regimes = pd.DataFrame({"start": [pd.Timestamp("2023-01-01")], "end": [pd.Timestamp("2024-06-28")],
                            "label": ["model drift"]})
    res = {}
    f = plot_divergence_timeseries(panel, horizons=[3], regime_shading=regimes,
                                   threshold_lines=[-10, 10], show_settlements=False, backend="matplotlib")
    res["ch77_divergence_timeseries"] = save(f, out, "ch77_divergence_timeseries")
    cohorts = panel.as_cohorts()
    conv = analyze_convergence(cohorts)
    f = plot_funnel(conv, cohorts=cohorts, backend="matplotlib")
    res["ch77_funnel"] = save(f, out, "ch77_funnel")
    q3 = convergence_by_quantile(panel, horizons=[3], convergence_threshold=3.0)
    f = plot_convergence_by_quantile(q3, metric="convergence_rate", backend="matplotlib")
    res["ch77_convergence_by_quantile"] = save(f, out, "ch77_convergence_by_quantile")
    post = posterior_convergence_probability(panel, horizon=3)
    f = plot_convergence_outcomes(post, backend="matplotlib")
    res["ch77_convergence_outcomes"] = save(f, out, "ch77_convergence_outcomes")
    reset_config()
    return res


# --------------------------------------------------------------------------
# Chapter 78
# --------------------------------------------------------------------------
def figs_78(out: Path) -> dict:
    from py_signals.analysis import stationary_block_bootstrap

    style()
    ns = run_chapter("78")
    panel, pos, neg = ns["panel"], ns["pos"], ns["neg"]
    res = {}

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for p, lab, col, mk in ((panel, "raw", "black", "o"), (pos, "carry_rate = +0.087", RED, "s"),
                            (neg, "carry_rate = -0.087", GREEN, "^")):
        m = mean_by_horizon(p)
        ax.plot(m.index, m.values, marker=mk, color=col, label=lab)
    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.invert_xaxis()
    ax.set_xlabel("Relative horizon (months to delivery)")
    ax.set_ylabel("Mean divergence (USD/t)")
    ax.set_title("Carry adjustment: the sign decides whether it removes or doubles the slope")
    ax.legend(fontsize=8)
    res["ch78_carry_adjusted_by_horizon"] = save(fig, out, "ch78_carry_adjusted_by_horizon")

    hl = ns["hl"].copy()
    ok = hl["is_mean_reverting"].astype(bool)
    rev = hl[ok]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.hist(rev["half_life"].clip(upper=6), bins=np.arange(0, 6.01, 0.5), color=BLUE, edgecolor="white")
    a1.axvline(rev["half_life"].median(), color=ORANGE, lw=2, label=f"Median {rev['half_life'].median():.2f} weeks")
    a1.set_xlabel("Half-life (weeks; values above 6 shown at 6)")
    a1.set_ylabel("Target months")
    a1.set_title(f"Half-life where AR(1) reverts ({len(rev)} of {len(hl)} targets)")
    a1.legend(fontsize=8)
    tp = pd.PeriodIndex(hl["target_period"], freq="M").to_timestamp()
    a2.scatter(tp[ok.values], hl.loc[ok, "phi"], color=BLUE, s=18, label="Mean-reverting")
    a2.scatter(tp[~ok.values], hl.loc[~ok, "phi"], color=RED, s=18, label="Not mean-reverting")
    a2.axhline(0, color="black", lw=0.8)
    a2.set_xlabel("Target month")
    a2.set_ylabel("AR(1) coefficient phi")
    a2.set_title("Persistence per target month")
    a2.legend(fontsize=8)
    res["ch78_half_life_by_target"] = save(fig, out, "ch78_half_life_by_target")

    div, move = ns["div"], ns["move"]
    pairs = np.column_stack([div, move])
    slope = lambda a: np.polyfit(a[:, 0], a[:, 1], 1)[0]
    boot = stationary_block_bootstrap(pairs, slope, rng=7)
    lo, hi = ns["block_bootstrap_ci"](pairs, slope, rng=7)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.5, 4))
    a1.scatter(div, move, s=18, color=BLUE, alpha=0.8)
    xs = np.linspace(div.min(), div.max(), 50)
    s0, b0 = np.polyfit(div, move, 1)
    a1.plot(xs, s0 * xs + b0, color=ORANGE, lw=2, label=f"OLS line, slope {s0:.3f}")
    a1.set_xlabel("Entry gap at M+3 (USD/t)")
    a1.set_ylabel("Forward move to M+0 (USD/t)")
    a1.set_title(f"{len(div)} overlapping cohorts")
    a1.legend(fontsize=8)
    a2.hist(boot, bins=40, color=BLUE, alpha=0.8)
    a2.axvline(lo, color=RED, ls="--", lw=1.5, label=f"95% CI [{lo:.3f}, {hi:.3f}]")
    a2.axvline(hi, color=RED, ls="--", lw=1.5)
    a2.axvline(0, color="black", lw=1)
    a2.set_xlabel("Slope in a block-bootstrap resample")
    a2.set_ylabel("Resamples")
    a2.set_title("Stationary block bootstrap of the slope")
    a2.legend(fontsize=8)
    res["ch78_slope_and_bootstrap"] = save(fig, out, "ch78_slope_and_bootstrap")

    rb = ns["rb"]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    ax.plot(rb["observation_date"], rb["cusum_pos"], color=BLUE, label="cusum_pos")
    ax.plot(rb["observation_date"], rb["cusum_neg"], color=ORANGE, label="cusum_neg")
    ax.axhline(4.0, color=GREY, ls="--", label="threshold 4.0")
    ax.axvline(pd.Timestamp("2023-01-01"), color=RED, ls=":", label="bias starts (2023-01-01)")
    ax.set_xlabel("Observation date")
    ax.set_ylabel("CUSUM statistic")
    ax.set_title("detect_regime_breaks: the alarm arrives long after the drift began")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    res["ch78_cusum_regime_break"] = save(fig, out, "ch78_cusum_regime_break")
    return res


BUILDERS = {"51": figs_51, "52": figs_52, "53": figs_53, "54": figs_54, "55": figs_55,
            "76": figs_76, "77": figs_77, "78": figs_78}


def build(out: Path = DEFAULT_OUT, only: list[str] | None = None) -> dict:
    written: dict = {}
    for num, fn in BUILDERS.items():
        if only and num not in only:
            continue
        written.update(fn(out))
    return written


def main() -> None:
    args = sys.argv[1:]
    out = Path(args[0]) if args and not args[0].isdigit() else DEFAULT_OUT
    only = [a for a in args if a.isdigit()] or None
    for stem, p in build(out, only).items():
        print(p)


if __name__ == "__main__":
    main()
