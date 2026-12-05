#!/usr/bin/env python3
"""Figures added in the second textbook review, group g02 (judging, resampling, tuning).

    python textbook/scripts/generate_review2_g02_judging_figures.py

Every plotted quantity is computed with py-tidymodels (py_yardstick, py_rsample,
py_parsnip, py_tune, py_backtest) on seeded synthetic data or on the chapters' own
code, which is executed here fence by fence. Nothing is typed in by hand.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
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
CHAPTERS = REPO / "textbook" / "textbook" / "chapters"
IMAGES = REPO / "textbook" / "textbook" / "images"
C = list(ay.CYCLE)
written: list[str] = []
# Files this script owns. Any other existing PNG is never overwritten.
OWN = {
    "ch09_interval_coverage.png", "ch09_roc_pr_curves.png", "ch10_sliding_resamples.png",
    "ch12_regularisation_path.png", "ch95_gini_gain_and_reliability.png",
    "ch101_vintage_rmse_and_loss_lag1.png", "ch102_outer_fold_weights.png",
}


def run_fences(fname: str, stop_at: str) -> dict:
    """Execute a chapter's python fences in order until one contains ``stop_at``."""
    text = (CHAPTERS / fname).read_text(encoding="utf-8")
    parts = re.findall(r"```python[^\n]*\n(.*?)```", text, re.S)
    ns: dict = {"__name__": "__fig__"}
    old = Path.cwd()
    os.chdir(REPO)  # the chapters read data through repo-relative paths
    try:
        for part in parts:
            if "# end-replay\n" in part:
                part = part.split("# end-replay\n", 1)[1]
            with contextlib.redirect_stdout(io.StringIO()):
                exec(part, ns)
            if stop_at in part:
                return ns
    finally:
        os.chdir(old)
    raise RuntimeError(f"marker {stop_at!r} not found in {fname}")


def save(fig, name: str) -> None:
    out = IMAGES / name
    if out.exists() and name not in OWN:
        raise FileExistsError(f"refusing to overwrite {out}")
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    written.append(name)
    print("wrote", name)


# --------------------------------------------------------------------------- ch09
def ch09_interval_coverage() -> None:
    from py_yardstick import interval_coverage, interval_width, winkler_score

    actual = pd.Series([215000, 178500, 302000, 245900, 189000, 267500, 224000, 198750, 311200, 256000])
    lower = pd.Series([198000, 172000, 289000, 230000, 195000, 250000, 210000, 190000, 295000, 240000])
    upper = pd.Series([232000, 190000, 315000, 260000, 210000, 280000, 235000, 205000, 320000, 270000])
    cov = float(interval_coverage(actual, lower, upper)["value"].iloc[0])
    wid = float(interval_width(lower, upper)["value"].iloc[0])
    wink = float(winkler_score(actual, lower, upper, alpha=0.05)["value"].iloc[0])
    inside = (actual >= lower) & (actual <= upper)
    x = np.arange(len(actual))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.vlines(x, lower / 1e3, upper / 1e3, color=C[0], lw=6, alpha=0.55, label="interval")
    ax.scatter(x[inside], actual[inside] / 1e3, color=C[1], s=46, zorder=3, label="actual, inside")
    ax.scatter(x[~inside], actual[~inside] / 1e3, color=C[2], s=70, marker="X", zorder=3, label="actual, outside")
    ax.set_xticks(x, [f"house {i + 1}" for i in x], rotation=45, ha="right")
    ax.set_ylabel("sale price ($ thousands)")
    ax.set_title(f"Nominal 95% intervals: coverage {cov:.0%}, width ${wid / 1e3:.1f}k, Winkler {wink / 1e3:.1f}k")
    ax.legend(loc="upper left", fontsize=8)
    save(fig, "ch09_interval_coverage.png")


def ch09_roc_pr() -> None:
    from py_yardstick import pr_auc, pr_curve, roc_auc, roc_curve

    rng = np.random.default_rng(42)
    n = 600
    y = (rng.random(n) < 0.2).astype(int)  # 20% positives
    score = np.clip(0.2 + 0.28 * y + rng.normal(0, 0.22, n), 0.01, 0.99)
    truth, prob = pd.Series(y), pd.Series(score)
    roc, pr = roc_curve(truth, prob), pr_curve(truth, prob)
    auc = float(roc_auc(truth, prob)["value"].iloc[0])
    pauc = float(pr_auc(truth, prob)["value"].iloc[0])
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    xcol = [c for c in roc.columns if "fpr" in c.lower() or "1_minus" in c.lower() or "false" in c.lower()][0]
    ycol = [c for c in roc.columns if "tpr" in c.lower() or "sens" in c.lower() or "true_pos" in c.lower() or "recall" in c.lower()][0]
    axes[0].plot(roc[xcol], roc[ycol], color=C[0], lw=2)
    axes[0].plot([0, 1], [0, 1], ls=":", color=ay.AYU_MUTED)
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title=f"ROC curve, roc_auc {auc:.3f}")
    rcol = [c for c in pr.columns if "recall" in c.lower()][0]
    pcol = [c for c in pr.columns if "precision" in c.lower()][0]
    axes[1].plot(pr[rcol], pr[pcol], color=C[1], lw=2)
    axes[1].axhline(y.mean(), ls=":", color=ay.AYU_MUTED, label=f"prevalence {y.mean():.2f}")
    axes[1].set(xlabel="recall", ylabel="precision", title=f"Precision-recall curve, pr_auc {pauc:.3f}")
    axes[1].legend(fontsize=8)
    save(fig, "ch09_roc_pr_curves.png")


# --------------------------------------------------------------------------- ch10
def ch10_sliding() -> None:
    from py_rsample import sliding_window

    n = 14
    frame = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=n, freq="D"), "y": np.arange(n)})
    specs = [
        ("sliding_window(lookback=3, assess_start=1, assess_stop=2)",
         sliding_window(frame, lookback=3, assess_start=1, assess_stop=2)),
        ("sliding_window(lookback=3, assess_start=1, assess_stop=2, step=3)",
         sliding_window(frame, lookback=3, assess_start=1, assess_stop=2, step=3)),
        ("sliding_window(lookback=3, assess_start=3, assess_stop=4)",
         sliding_window(frame, lookback=3, assess_start=3, assess_stop=4)),
    ]
    fig, axes = plt.subplots(len(specs), 1, figsize=(8.5, 7.2), sharex=True)
    for ax, (title, rs) in zip(axes, specs):
        for i, split in enumerate(rs):
            a, b = split.analysis()["y"].to_numpy(), split.assessment()["y"].to_numpy()
            ax.scatter(a, np.full(len(a), i), marker="s", s=90, color=C[0])
            ax.scatter(b, np.full(len(b), i), marker="s", s=90, color=C[3])
        ax.set_ylabel("split")
        ax.set_yticks(range(len(rs)), [str(i + 1) for i in range(len(rs))])
        ax.invert_yaxis()
        ax.set_title(f"{title}: {len(rs)} splits", fontsize=9, loc="left")
    axes[-1].set_xticks(range(n))
    axes[-1].set_xlabel("row position (gold = analysis, blue = assessment)")
    save(fig, "ch10_sliding_resamples.png")


# --------------------------------------------------------------------------- ch12
def ch12_regularisation_path() -> None:
    from py_parsnip import linear_reg

    rng = np.random.default_rng(42)
    n, p = 120, 8
    base = rng.normal(size=(n, 1))
    X = 0.6 * base + rng.normal(size=(n, p))  # correlated predictors
    beta = np.array([3.0, -2.0, 1.5, 0.0, 0.0, 0.8, 0.0, 0.0])
    df = pd.DataFrame(X, columns=[f"x{i + 1}" for i in range(p)])
    df["y"] = X @ beta + rng.normal(0, 2.5, n)
    train, test = df.iloc[:60], df.iloc[60:]
    formula = "y ~ " + " + ".join(df.columns[:p])
    penalties = np.logspace(-3, 0.7, 25)
    coefs, tr, te = [], [], []
    for lam in penalties:
        fit = linear_reg(penalty=float(lam), mixture=1.0).set_engine("sklearn").fit(train, formula)
        _, co, _ = fit.extract_outputs()
        co = co[co["variable"].isin(df.columns[:p])].set_index("variable")["coefficient"]
        coefs.append(co.reindex(df.columns[:p]).to_numpy())
        for part, store in ((train, tr), (test, te)):
            pred = fit.predict(part)[".pred"].to_numpy()
            store.append(float(np.sqrt(np.mean((part["y"].to_numpy() - pred) ** 2))))
    coefs = np.array(coefs)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for j in range(p):
        axes[0].plot(penalties, coefs[:, j], color=C[j % len(C)], lw=1.8,
                     ls="-" if j < len(C) else "--", label=df.columns[j])
    axes[0].set_xscale("log")
    axes[0].set(xlabel="penalty (lasso, mixture = 1)", ylabel="coefficient", title="Lasso coefficient path")
    axes[0].legend(ncol=2, fontsize=7)
    axes[1].plot(penalties, tr, color=C[0], lw=2, label="train RMSE")
    axes[1].plot(penalties, te, color=C[2], lw=2, label="test RMSE")
    best = int(np.argmin(te))
    axes[1].scatter([penalties[best]], [te[best]], color=C[3], zorder=3, s=60, label=f"best test, penalty {penalties[best]:.3f}")
    axes[1].set_xscale("log")
    axes[1].set(xlabel="penalty (lasso, mixture = 1)", ylabel="RMSE", title="Train and test error against penalty")
    axes[1].legend(fontsize=8)
    save(fig, "ch12_regularisation_path.png")


# --------------------------------------------------------------------------- ch95
def ch95_gain_and_reliability() -> None:
    from py_yardstick import gain_curve, gini

    ns = run_fences("95-wape-gini-calibration-and-shared-residuals.md", "probs = zero_probs(")
    hold, truth, probs = ns["hold"], ns["truth"], ns["probs"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for name, col in (("lag1", C[0]), ("lag12", C[2])):
        g = gain_curve(hold["truth"], hold[name], mode="regression")
        xcol, ycol = g.columns[0], g.columns[1]
        gi = float(gini(hold["truth"], hold[name])["value"].iloc[0])
        axes[0].plot(g[xcol] / g[xcol].max(), g[ycol] / g[ycol].max(), color=col, lw=2,
                     label=f"{name}, Gini {gi:.3f}")
    axes[0].plot([0, 1], [0, 1], ls=":", color=ay.AYU_MUTED, label="random order")
    axes[0].set(xlabel="share of rows, ranked by forecast", ylabel="cumulative share of truth",
                title="Gain curves of two persistence forecasts")
    axes[0].legend(fontsize=8)
    bins = np.linspace(0, 1, 11)
    for (name, p), col in zip(probs.items(), (C[0], C[1])):
        idx = np.clip(np.digitize(p, bins) - 1, 0, 9)
        keep = [b for b in range(10) if (idx == b).sum() >= 5]
        mean_p = [p[idx == b].mean() for b in keep]
        freq = [truth[idx == b].mean() for b in keep]
        cnt = np.array([(idx == b).sum() for b in keep])
        axes[1].plot(mean_p, freq, color=col, lw=1.2, alpha=0.7)
        axes[1].scatter(mean_p, freq, s=20 + 600 * cnt / cnt.max(), color=col, alpha=0.85, label=name)
    axes[1].plot([0, 1], [0, 1], ls=":", color=ay.AYU_MUTED, label="perfect calibration")
    axes[1].set(xlabel="mean predicted probability of a zero month", ylabel="observed share of zero months",
                title="Reliability, marker area = rows in bin")
    axes[1].legend(fontsize=8)
    save(fig, "ch95_gini_gain_and_reliability.png")


# --------------------------------------------------------------------------- ch101
def ch101_backtest_spread() -> None:
    from py_yardstick import residual_lag1

    ns = run_fences("101-calibrators-forecast-comparison-and-unrankable-metrics.md", "residual_lag1(d)")
    bt, d = ns["bt"], ns["d"]
    met = bt.collect_metrics()
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    rm = met[met["metric"] == "rmse"] if "metric" in met.columns else met
    wcol = "wflow_id"
    vcol = [c for c in rm.columns if "vintage" in c.lower()][0]
    for (wid, g), col in zip(rm.groupby(wcol), (C[0], C[2])):
        g = g.sort_values(vcol)
        axes[0].plot(range(1, len(g) + 1), g["value"].to_numpy(), marker="o", color=col, lw=1.6, label=wid)
    axes[0].set(xlabel="vintage (backtest fold)", ylabel="RMSE of the 3-month forecast",
                title="RMSE of each backtest vintage")
    axes[0].legend(fontsize=8)
    pairs = residual_lag1(d)
    r = float(pairs["resid"].corr(pairs["resid_lag1"]))
    axes[1].scatter(pairs["resid_lag1"], pairs["resid"], color=C[1], s=36)
    axes[1].axhline(0, color=ay.AYU_BORDER, lw=0.8)
    axes[1].axvline(0, color=ay.AYU_BORDER, lw=0.8)
    axes[1].set(xlabel="loss differential at t-1", ylabel="loss differential at t",
                title=f"Loss differential, lag-1 pairs (r = {r:.3f})")
    save(fig, "ch101_vintage_rmse_and_loss_lag1.png")


# --------------------------------------------------------------------------- ch102
def ch102_fold_weights() -> None:
    ns = run_fences("102-nested-tuning-with-every-tuner.md", "ts_run.collect_metrics(summarize=False")
    design, w, ts_run = ns["ts_design"], ns["w"], ns["ts_run"]
    sizes = [len(s.analysis()) for s in design.outer]
    weights = dict(zip(design.outer_ids, w))
    per_fold = ts_run.collect_metrics(summarize=False)["value"].to_numpy()
    plain = float(ts_run.collect_metrics()["mean"].iloc[0])
    weighted = float(ts_run.collect_metrics(weights=weights)["mean"].iloc[0])
    ids = list(design.outer_ids)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(ids, w, color=C[0])
    for i, (s, v) in enumerate(zip(sizes, w)):
        axes[0].text(i, v + 0.005, f"{s} rows\nw = {v:.3f}", ha="center", fontsize=8)
    axes[0].set(ylabel="outer-fold weight", title="Outer-fold weights by analysis size")
    axes[0].set_ylim(0, max(w) * 1.3)
    axes[1].plot(ids, per_fold, marker="o", color=C[2], lw=1.8, label="outer fold RMSE")
    axes[1].axhline(plain, color=C[1], ls="--", label=f"unweighted mean {plain:.4f}")
    axes[1].axhline(weighted, color=C[3], ls="-.", label=f"weighted mean {weighted:.4f}")
    axes[1].set(ylabel="RMSE", title="Four outer folds, two summaries")
    axes[1].legend(fontsize=8)
    save(fig, "ch102_outer_fold_weights.png")


def main() -> None:
    ch09_interval_coverage()
    ch09_roc_pr()
    ch10_sliding()
    ch12_regularisation_path()
    ch95_gain_and_reliability()
    ch101_backtest_spread()
    ch102_fold_weights()
    missing = [n for n in written if not (IMAGES / n).exists()]
    assert not missing, missing
    print("done:", len(written), "figures")


if __name__ == "__main__":
    main()
