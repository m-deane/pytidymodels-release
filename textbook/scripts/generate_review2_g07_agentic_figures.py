#!/usr/bin/env python3
"""Figures for the agentic / production / MCP chapters (review 2, group g07).

    python textbook/scripts/generate_review2_g07_agentic_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Writes:

    ch32_gate_and_coverage.png      chapter 32 retrain gate ratio and monthly interval coverage
    ch30_cv_fold_layout.png         chapter 30 time_series_cv versus vfold_cv fold layout
    ch104_drift_batch.png           chapter 104 reference versus production batch, per feature
    ch158_tools_per_module.png      chapter 158 tools per module, split by annotation class
    ch163_search_rounds.png         chapter 163 iterative_search candidates by round

Chapters 32 and 104 are drawn from the chapter's own printed code: the script executes
the chapter's python fences in order and reads the frames they build. Everything else uses
seeded synthetic data or the running py_mcp server.
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import io
import os
import re
import sys
import tempfile
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
CHAPTERS = REPO / "textbook" / "textbook" / "chapters"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "textbook" / "textbook" / "images"
OUT.mkdir(parents=True, exist_ok=True)


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    assert path.exists() and path.stat().st_size > 0, path
    print("wrote", path)


def run_chapter_blocks(stem, upto, cwd=None):
    """Execute the first `upto` python fences of a chapter in one namespace."""
    text = (CHAPTERS / f"{stem}.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python[^\n]*\n(.*?)```", text, re.S)
    ns = {"__name__": "__chapter__"}
    old = os.getcwd()
    if cwd:
        os.chdir(cwd)
    try:
        for i, block in enumerate(blocks[:upto], 1):
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(block, f"{stem}:block{i}", "exec"), ns)
    finally:
        os.chdir(old)
    return ns


# ---------------------------------------------------------------- chapter 32
def fig_ch32():
    # blocks 1-7: data, retrain, gate, champion/challenger log, coverage, fallback
    ns = run_chapter_blocks("32-production-workflows", 7, cwd=REPO)
    gate, cov = ns["gate_table"], ns["cov"]
    labels = [pd.Timestamp(o).strftime("%b") for o in gate["origin"]]
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))

    ax = axes[0]
    colours = [ay.AYU_GREEN if p else ay.AYU_CORAL for p in gate["passes"]]
    ax.bar(x, gate["ratio"], color=colours)
    ax.axhline(0.90, color=ay.AYU_AMBER, ls="--", lw=1.2)
    ax.text(-0.45, 0.905, "gate: ratio at most 0.90", color=ay.AYU_AMBER, ha="left", va="bottom", fontsize=9)
    ax.set_xticks(x, labels)
    ax.set_ylim(0.6, 1.02)
    ax.set_ylabel("model MAE / seasonal-naive MAE")
    ax.set_title("Backtest gate at each monthly origin (2022)")

    ax = axes[1]
    ax.plot(x, cov["coverage"], marker="o", color=ay.AYU_BLUE)
    ax.axhline(0.90, color=ay.AYU_GREEN, ls="--", lw=1.2)
    ax.axhline(0.80, color=ay.AYU_CORAL, ls=":", lw=1.2)
    ax.text(0, 0.905, "nominal 0.90", color=ay.AYU_GREEN, fontsize=9, va="bottom")
    ax.text(0, 0.805, "fallback below 0.80", color=ay.AYU_CORAL, fontsize=9, va="bottom")
    ax.set_xticks(x, labels)
    ax.set_ylim(0.55, 1.05)
    ax.set_ylabel("share of days inside the 90% interval")
    ax.set_title("Realised conformal coverage by month")
    save(fig, "ch32_gate_and_coverage.png")


# ---------------------------------------------------------------- chapter 30
def fig_ch30():
    from py_rsample import time_series_cv, vfold_cv

    n = 140
    data = pd.DataFrame({"date": pd.date_range("2022-01-01", periods=n, freq="D"), "y": np.arange(n, dtype=float)})
    ts = list(time_series_cv(data, date_column="date", initial="70 days", assess="14 days", skip="14 days", cumulative=True))
    vf = list(vfold_cv(data, v=5, seed=42))

    def draw(ax, splits, title):
        for k, s in enumerate(splits):
            train, test = np.asarray(s.split.in_id), np.asarray(s.split.out_id)
            ax.scatter(train, np.full(len(train), k), marker="|", s=60, color=ay.AYU_BLUE, label="train" if k == 0 else None)
            ax.scatter(test, np.full(len(test), k), marker="|", s=60, color=ay.AYU_AMBER, label="test" if k == 0 else None)
        ax.set_yticks(range(len(splits)), [f"fold {i + 1}" for i in range(len(splits))])
        ax.invert_yaxis()
        ax.set_xlabel("row position in the dated series")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharex=True)
    draw(axes[0], ts, f"time_series_cv ({len(ts)} folds)")
    draw(axes[1], vf, "vfold_cv (5 folds)")
    save(fig, "ch30_cv_fold_layout.png")


# --------------------------------------------------------------- chapter 104
def fig_ch104():
    from scipy import stats

    with tempfile.TemporaryDirectory() as tmp:
        ns = run_chapter_blocks("104-model-cards-monitoring-data-and-overlap", 9, cwd=tmp)
    train, batch, dash = ns["train"], ns["batch"], ns["dash"]
    scores = dash["drift_status"]["drift_scores"]
    feats = ns["features"]
    fig, axes = plt.subplots(1, len(feats), figsize=(4 * len(feats), 3.6))
    for ax, col in zip(np.atleast_1d(axes), feats):
        both = np.concatenate([train[col], batch[col]])
        bins = np.histogram_bin_edges(both, bins=14)
        ax.hist(train[col], bins=bins, density=True, alpha=0.65, color=ay.AYU_BLUE, label="training reference")
        ax.hist(batch[col], bins=bins, density=True, alpha=0.65, color=ay.AYU_AMBER, label="production batch")
        s = scores[col]
        ks = stats.ks_2samp(train[col], batch[col]).pvalue
        flag = "drifted" if s["drifted"] else "no drift"
        p_text = "p < 0.0001" if s["score"] < 1e-4 else f"p = {s['score']:.4f}"
        ax.set_title(f"{col}: KS {p_text} ({flag})")
        assert abs(ks - s["score"]) < 1e-6
        ax.set_xlabel(col)
        ax.set_yticks([])
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    save(fig, "ch104_drift_batch.png")


# --------------------------------------------------------------- chapter 158
def fig_ch158():
    from py_mcp.annotations import annotations_for
    from py_mcp.server import mcp

    async def gather():
        return await mcp.list_tools()

    tools = asyncio.run(gather())
    classes = collections.defaultdict(lambda: collections.Counter())
    for tool in tools:
        module = tool.fn.__module__.split(".")[-1]
        a = annotations_for(tool.name)
        if a.read_only_hint:
            kind = "read-only"
        elif a.destructive_hint:
            kind = "mutating, destructive"
        else:
            kind = "mutating, not destructive"
        classes[module][kind] += 1
    order = sorted(classes, key=lambda m: -sum(classes[m].values()))
    kinds = [("read-only", ay.AYU_GREEN), ("mutating, not destructive", ay.AYU_AMBER), ("mutating, destructive", ay.AYU_CORAL)]
    fig, ax = plt.subplots(figsize=(8.5, 6))
    left = np.zeros(len(order))
    for kind, colour in kinds:
        vals = np.array([classes[m][kind] for m in order])
        ax.barh(order, vals, left=left, color=colour, label=kind)
        left += vals
    for i, total in enumerate(left):
        ax.text(total + 0.2, i, str(int(total)), va="center", fontsize=9, color=ay.AYU_TEXT)
    ax.invert_yaxis()
    ax.set_xlabel("registered tools")
    ax.set_title(f"{len(tools)} tools across {len(order)} modules, by annotation class (live server)")
    ax.legend(frameon=False, loc="lower right")
    save(fig, "ch158_tools_per_module.png")


# --------------------------------------------------------------- chapter 163
def fig_ch163():
    from py_parsnip import linear_reg
    from py_rsample import vfold_cv
    from py_workflowsets import iterative_search

    rng = np.random.default_rng(3)
    n = 120
    data = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n), "x3": rng.normal(size=n)})
    data["y"] = 2 * data["x1"] - 1.5 * data["x2"] + rng.normal(0, 0.5, n)
    cv = vfold_cv(data, v=4, seed=1)
    res = iterative_search(data, ["y ~ x3", "y ~ x1"], [linear_reg()], cv, max_rounds=4)
    tab = res.score_table
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for rnd, grp in tab.groupby("round"):
        xs = np.full(len(grp), rnd) + np.linspace(-0.12, 0.12, len(grp)) * (len(grp) > 1)
        ax.errorbar(xs, grp["mean"], yerr=grp["std_err"], fmt="o", color=ay.AYU_BLUE, capsize=3)
        for xi, (_, row) in zip(xs, grp.iterrows()):
            ax.annotate(row["formula"].replace("y ~ ", ""), (xi, row["mean"]), textcoords="offset points",
                        xytext=(8, 4), fontsize=8, color=ay.AYU_MUTED)
    best = tab.groupby("round")["mean"].min().cummin()
    ax.plot(best.index, best.values, marker="s", color=ay.AYU_GREEN, lw=1.6, label="running best")
    ax.set_xticks(sorted(tab["round"].unique()))
    ax.set_xlabel("round")
    ax.set_ylabel("cross-validated RMSE (mean, bars = one SE)")
    ax.set_title(f"iterative_search: candidates by round, stop = {res.convergence_reason}")
    ax.legend(frameon=False)
    save(fig, "ch163_search_rounds.png")


if __name__ == "__main__":
    for fn in (fig_ch32, fig_ch30, fig_ch104, fig_ch158, fig_ch163):
        fn()
    print("done")
