#!/usr/bin/env python3
"""Regenerate the Chapter 86 figures (filter scores, retained predictors, safety).

    python textbook/scripts/generate_ch86_selection_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Every figure is computed from the
chapter's own seeded data with the real py_recipes code (filter_scores,
step_predictor_retain, step_filter_chisq); nothing is drawn by hand.
"""

from __future__ import annotations

import sys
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

from py_recipes import recipe  # noqa: E402
from py_recipes.filter_scores import (  # noqa: E402
    bind_scores,
    fill_safe_values,
    rank_best_score,
    score_filter,
)

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150
C_MARG, C_COND, C_IMP = "#c0582b", "#2a7f62", "#8a8a8a"
SCORES = ["cor_pearson", "aov_pval", "mutual_info", "imp_rf", "imp_rf_permutation",
          "imp_rf_conditional"]


def make_numeric():
    """400 rows; x2 is a 0.92-correlated proxy of x1 with no effect of its own."""
    rng = np.random.default_rng(86)
    n = 400
    x1 = rng.normal(size=n)
    x2 = 0.92 * x1 + np.sqrt(1 - 0.92**2) * rng.normal(size=n)
    x3, x4, x5, x6 = rng.normal(size=(4, n))
    y = 3 * x1 + 1.5 * x3 + 0.5 * x6 + rng.normal(size=n)
    return pd.DataFrame(dict(y=y, x1=x1, x2=x2, x3=x3, x4=x4, x5=x5, x6=x6))


def make_categorical():
    rng = np.random.default_rng(86)
    n = 240
    seg = rng.choice(["low", "mid", "high"], size=n, p=[0.4, 0.35, 0.25])
    follow = pd.Series(seg).map({"low": "north", "mid": "south", "high": "east"}).to_numpy()
    region = np.where(rng.random(n) < 0.55, follow, rng.choice(["north", "south", "east", "west"], size=n))
    return pd.DataFrame(dict(seg=seg, region=region,
                             tier=rng.choice(["a", "b", "c", "d"], size=n),
                             chan=rng.choice(["web", "store", "phone"], size=n)))


def score_table(df):
    return bind_scores({k: score_filter(k, df, "y") for k in SCORES})


def fig_score_heatmap(df, out):
    W = score_table(df)
    filled = fill_safe_values(W)
    dirs = W.attrs["directions"]
    good = pd.DataFrame(index=filled.index)
    for c in filled.columns:  # 0 = worst, 1 = best within the score, direction aware
        v = filled[c].astype(float)
        span = v.max() - v.min()
        g = (v - v.min()) / span if span > 0 else v * 0
        good[c] = g if dirs[c] == "maximize" else 1 - g
    ranks = rank_best_score(W)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [3, 1.2]})
    im = a1.imshow(good.to_numpy(), cmap="Greens", vmin=0, vmax=1, aspect="auto")
    a1.set_xticks(range(len(good.columns)))
    a1.set_xticklabels([f"{c}\n({dirs[c][:3]})" for c in good.columns], fontsize=8)
    a1.set_yticks(range(len(good.index)))
    a1.set_yticklabels(good.index)
    for i in range(good.shape[0]):
        for j, c in enumerate(good.columns):
            val = filled.iloc[i][c]
            txt = f"{val:.1e}" if c == "aov_pval" and val < 1e-3 else f"{val:.3f}"
            a1.text(j, i, txt, ha="center", va="center", fontsize=8,
                    color="white" if good.iloc[i, j] > 0.6 else "black")
    a1.set_title("Filter scores per predictor (shade = how good, within each score)")
    fig.colorbar(im, ax=a1, fraction=0.03, label="relative goodness (0 worst, 1 best)")
    r = ranks.sort_values("mean_rank", ascending=False)
    a2.barh(r["variable"], r["mean_rank"], color=C_COND)
    a2.set_xlabel("mean rank over 6 scores\n(lower is better)")
    a2.set_title("rank_best_score()")
    fig.tight_layout()
    fig.savefig(out / "ch86_score_heatmap.png", dpi=DPI)
    plt.close(fig)


def fig_marginal_vs_conditional(df, out):
    W = score_table(df)
    cols = ["imp_rf", "imp_rf_permutation", "imp_rf_conditional"]
    labels = ["impurity (imp_rf)", "marginal permutation", "conditional permutation"]
    colors = [C_IMP, C_MARG, C_COND]
    x = np.arange(len(W))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for k, (c, lab, col) in enumerate(zip(cols, labels, colors)):
        ax.bar(x + (k - 1) * 0.27, W[c].to_numpy(), 0.27, label=lab, color=col)
    ax.set_xticks(x)
    ax.set_xticklabels(["x1 (driver)", "x2 (proxy of x1)", "x3 (driver)", "x4 (noise)",
                        "x5 (noise)", "x6 (weak driver)"], rotation=15)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("importance (drop in hold-out R$^2$ or impurity share)")
    ax.set_title("Importance of correlated predictors: marginal vs conditional (random forest)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "ch86_marginal_vs_conditional.png", dpi=DPI)
    plt.close(fig)


def fig_retained(df, out):
    expr = "cor_pearson > 0.1 & imp_rf_conditional > 0.01"
    prepped = recipe(df, "y ~ .").step_predictor_retain(expr).prep(df)
    tab = prepped.steps[0].scores_
    fig, ax = plt.subplots(figsize=(7.2, 5))
    for _, r in tab.iterrows():
        ax.scatter(r["cor_pearson"], r["imp_rf_conditional"], s=90,
                   color=C_COND if r["retained"] else C_MARG,
                   marker="o" if r["retained"] else "X", zorder=3)
        off = {"x4": (8, 10), "x5": (8, -14)}.get(r["variable"], (7, 5))
        ax.annotate(r["variable"], (r["cor_pearson"], r["imp_rf_conditional"]),
                    textcoords="offset points", xytext=off)
    ax.axvline(0.1, color="black", ls="--", lw=0.8)
    ax.axhline(0.01, color="black", ls="--", lw=0.8)
    ax.scatter([], [], color=C_COND, label="retained")
    ax.scatter([], [], color=C_MARG, marker="X", label="dropped")
    ax.set_xlabel("cor_pearson (absolute correlation with y); threshold 0.1")
    ax.set_ylabel("imp_rf_conditional; threshold 0.01")
    ax.set_title(f'step_predictor_retain("{expr}")')
    ax.legend(loc="center right")
    fig.tight_layout()
    fig.savefig(out / "ch86_retain_thresholds.png", dpi=DPI)
    plt.close(fig)


def fig_fisher(cat, out):
    chi = score_filter("chisq_pval", cat, "seg").set_index("variable")["score"]
    fis = score_filter("fisher_pval", cat, "seg").set_index("variable")["score"]
    seeds = {s: score_filter("fisher_pval", cat, "seg", random_state=s).set_index("variable")["score"]
             for s in (0, 1, 7)}
    fig, ax = plt.subplots(figsize=(8, 4.4))
    x = np.arange(len(chi))
    ax.bar(x - 0.2, -np.log10(chi.clip(lower=1e-12)), 0.4, label="chi-squared p", color=C_IMP)
    ax.bar(x + 0.2, -np.log10(fis), 0.4, label="Fisher r x c, 9999 resamples (seed 0)", color=C_COND)
    for s, v in seeds.items():
        ax.scatter(x + 0.2, -np.log10(v), color="black", s=14, zorder=3,
                   label="same test, seeds 0/1/7" if s == 0 else None)
    ax.axhline(4, color=C_MARG, ls="--", lw=1)
    ax.text(len(chi) - 0.5, 4.2, "floor of a 9999-resample test: p = 1/10000", color=C_MARG,
            ha="right", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(chi.index)
    ax.set_ylabel("-log10(p-value)  (larger = stronger evidence)")
    ax.set_title("Association of each categorical predictor with the 3-class outcome\n(chi-squared p is 0.0 for region, drawn at the 1e-12 clip)")
    ax.set_ylim(0, 13)
    ax.legend(loc="upper right", fontsize=8, bbox_to_anchor=(1, 0.98))
    fig.tight_layout()
    fig.savefig(out / "ch86_fisher_rxc.png", dpi=DPI)
    plt.close(fig)


def build(out_dir=DEFAULT_OUT):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, cat = make_numeric(), make_categorical()
    fig_score_heatmap(df, out)
    fig_marginal_vs_conditional(df, out)
    fig_retained(df, out)
    fig_fisher(cat, out)
    return sorted(p.name for p in out.glob("ch86_*.png"))


if __name__ == "__main__":
    print("\n".join(build(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUT)))
