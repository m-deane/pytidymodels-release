#!/usr/bin/env python3
"""Regenerate the figures for chapters 42, 49 and 95 to 105.

    python textbook/scripts/generate_ch42_ch49_ch95_ch105_figures.py [OUT_DIR] [chapter ...]

Default OUT_DIR is textbook/textbook/images. Each figure is drawn from the objects
the chapter's own python blocks leave behind: the script reads the chapter
markdown, executes its ```python blocks in one namespace (in the order they are
printed, from the repository root) and plots the resulting frames and fits. No
number is typed in by hand. Chapter 42 has no modelling code, so its figure reads
the annotation tables in py_mcp.annotations directly. Chapter 104's MLflow blocks
need the optional mlflow package, so only its py_causal block is executed.

Every chapter seeds its own random number generators, so the figures are the
same on every run. Matplotlib with the Agg backend, dpi=150. Where the library
returns a plotly figure (chapter 104), the same arrays are redrawn in matplotlib
from the plotly traces.
"""

from __future__ import annotations

import contextlib
import io
import os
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

CHAPTERS = REPO_ROOT / "textbook" / "textbook" / "chapters"
DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150
BLUE, ORANGE, GREEN, RED, GREY, PURPLE = (
    "#1f6feb", "#e8710a", "#1a8f4c", "#c62828", "#6b7280", "#7b3fb5")
PYTHON_BLOCK_RE = re.compile(r"```python[^\n]*\n(.*?)```", re.S)


def chapter_blocks(number: int) -> list:
    """The python code blocks of a chapter, in page order."""
    (path,) = CHAPTERS.glob(f"{number}-*.md")
    return PYTHON_BLOCK_RE.findall(path.read_text(encoding="utf-8"))


def run_chapter(number: int, through: str = None, only: str = None, prelude: str = "") -> dict:
    """Execute a chapter's python blocks and return the namespace.

    ``through`` runs every block up to and including the first one that contains
    that text. ``only`` runs just the first block that contains that text.
    ``prelude`` is executed first (imports a skipped block would have made).
    Printed output is discarded; an exception in a block is raised.
    """
    blocks = chapter_blocks(number)
    marker = only if only is not None else through
    if marker is not None:
        hits = [i for i, b in enumerate(blocks) if marker in b]
        if not hits:
            raise RuntimeError(f"chapter {number}: no python block contains {marker!r}")
        blocks = [blocks[hits[0]]] if only is not None else blocks[: hits[0] + 1]
    ns = {"__name__": "__chapter__"}
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        exec(prelude, ns)
        for i, block in enumerate(blocks):
            exec(compile(block, f"<chapter {number} block {i}>", "exec"), ns)
    return ns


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
# Chapter 42: MCP tool annotations
# --------------------------------------------------------------------------
def ch42(out: Path, written: list):
    from py_mcp.annotations import MUTATING_TOOLS, READ_ONLY_TOOLS, annotations_for

    rows = []
    for name in sorted(READ_ONLY_TOOLS) + sorted(MUTATING_TOOLS):
        a = annotations_for(name)
        hints = a.model_dump(by_alias=True)  # camelCase keys on every mcp version
        rows.append({"tool": name, "read_only": bool(hints["readOnlyHint"]),
                     "destructive": bool(hints["destructiveHint"]),
                     "idempotent": bool(hints["idempotentHint"]),
                     "open_world": bool(hints["openWorldHint"])})
    tools = pd.DataFrame(rows)
    mutating = tools[~tools["read_only"]].sort_values(
        ["destructive", "idempotent", "open_world", "tool"], ascending=[False, True, True, True])
    counts = {"read-only\n(host may skip the prompt)": int(tools["read_only"].sum()),
              "mutating, destructive\n(host asks)": int(mutating["destructive"].sum()),
              "mutating, not destructive\n(host asks)": int((~mutating["destructive"]).sum())}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 6.4), gridspec_kw={"width_ratios": [1, 1.25]})
    bars = ax1.bar(list(counts), list(counts.values()), color=[GREEN, RED, ORANGE])
    for b, v in zip(bars, counts.values()):
        ax1.text(b.get_x() + b.get_width() / 2, v + 1, str(v), ha="center", fontsize=10)
    ax1.tick_params(axis="x", labelsize=8)
    _style(ax1, "", "number of tools", f"{len(tools)} annotated py_mcp tools by class")

    flags = mutating[["destructive", "idempotent", "open_world"]].to_numpy().astype(float)
    ax2.imshow(flags, aspect="auto", cmap="Oranges", vmin=0, vmax=1.6)
    ax2.set_yticks(range(len(mutating)))
    ax2.set_yticklabels(mutating["tool"], fontsize=7)
    ax2.set_xticks(range(3))
    ax2.set_xticklabels(["destructiveHint", "idempotentHint", "openWorldHint"], fontsize=8)
    for i in range(flags.shape[0]):
        for j in range(flags.shape[1]):
            ax2.text(j, i, "True" if flags[i, j] else "False", ha="center", va="center", fontsize=6.5)
    ax2.set_title(f"Hints on the {len(mutating)} mutating tools", fontsize=10)
    _save(fig, out, "ch42_tool_annotation_classes.png", written)


# --------------------------------------------------------------------------
# Chapter 49: RMSE against decision cost
# --------------------------------------------------------------------------
def ch49(out: Path, written: list):
    ns = run_chapter(49, through="for cu_ in (1, 2, 4, 9)")
    table, sweep = ns["table"], pd.DataFrame(ns["rows"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(table))
    ax1.bar(x - 0.2, table["rmse"], 0.4, color=GREY, label="RMSE")
    ax1.bar(x + 0.2, table["cost_per_day"], 0.4, color=ORANGE, label="cost per day (cu=4, co=1)")
    for i, (r, c) in enumerate(zip(table["rmse"], table["cost_per_day"])):
        ax1.text(i - 0.2, r, f"{r:,.0f}", ha="center", va="bottom", fontsize=7)
        ax1.text(i + 0.2, c, f"{c:,.0f}", ha="center", va="bottom", fontsize=7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(table.index, fontsize=8)
    ax1.legend(fontsize=8)
    _style(ax1, "", "demand units", "2023 test year: accuracy against cost")

    for col, colour in (("full_mean", GREY), ("quantile_tau", ORANGE), ("seasonal_naive", BLUE)):
        ax2.plot(sweep["cu/co"], sweep[col], marker="o", color=colour, label=col)
    ax2.set_xticks(sweep["cu/co"])
    ax2.legend(fontsize=8)
    _style(ax2, "cost of a unit short over cost of a unit long (cu/co)", "newsvendor cost per day",
           "Cost by ratio, quantile refitted at cu/(cu+co)")
    _save(fig, out, "ch49_rmse_vs_decision_cost.png", written)


# --------------------------------------------------------------------------
# Chapter 95: shared residuals
# --------------------------------------------------------------------------
def ch95(out: Path, written: list):
    ns = run_chapter(95, through="cross_model_residual_pca(resid)")
    resid, test, corr = ns["resid"], ns["test"], ns["corr"]
    names = list(resid)
    square = corr.pivot(index="model_a", columns="model_b", values="correlation").loc[names, names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.9, 1]})
    for name, colour in zip(names, (BLUE, ORANGE, GREEN)):
        ax1.plot(test["date"], resid[name], color=colour, lw=1.4, label=name)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.legend(fontsize=8)
    _style(ax1, "test month", "residual (truth minus prediction)",
           f"Residuals of {len(names)} models on the {len(test)} test months")

    im = ax2.imshow(square.to_numpy(), cmap="Blues", vmin=0.8, vmax=1.0)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels(names)
    for i in range(len(names)):
        for j in range(len(names)):
            ax2.text(j, i, f"{square.iloc[i, j]:.3f}", ha="center", va="center", fontsize=9,
                     color="white" if square.iloc[i, j] > 0.93 else "black")
    fig.colorbar(im, ax=ax2, fraction=0.046)
    ax2.set_title("cross_model_residual_correlation", fontsize=10)
    _save(fig, out, "ch95_shared_residuals.png", written)


# --------------------------------------------------------------------------
# Chapter 96: folds with and without a lag
# --------------------------------------------------------------------------
def ch96(out: Path, written: list):
    ns = run_chapter(96, only="audit_resamples(cv")
    df, time_series_cv, audit_resamples = ns["df"], ns["time_series_cv"], ns["audit_resamples"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), sharey=True)
    for ax, lag in zip(axes, (0, 7)):
        cv = time_series_cv(df, date_column="date", initial="60 days", assess="7 days",
                            skip="7 days", lag=lag, slice_limit=4)
        findings = len(audit_resamples(cv, date_column="date", target_horizon=7).findings)
        for i, split in enumerate(cv):
            tr, te = split.training()["date"], split.testing()["date"]
            ax.barh(i, (tr.max() - tr.min()).days + 1, left=tr.min(), color=BLUE, height=0.6,
                    label="training" if i == 0 else None)
            ax.barh(i, (te.max() - te.min()).days + 1, left=te.min(), color=ORANGE, height=0.6,
                    label="assessment" if i == 0 else None)
            gap = (te.min() - tr.max()).days - 1
            ax.text(te.max() + pd.Timedelta(days=2), i, f"gap {gap} d", va="center", fontsize=8)
        ax.set_yticks(range(len(cv)))
        ax.set_yticklabels([f"split {i + 1}" for i in range(len(cv))])
        ax.set_xlim(df["date"].min(), df["date"].max() + pd.Timedelta(days=14))
        ax.tick_params(axis="x", labelsize=8, rotation=20)
        ax.set_title(f"lag={lag}: audit findings for a 7-day horizon = {findings}", fontsize=10)
        ax.grid(alpha=0.25, axis="x")
    axes[0].legend(fontsize=8, loc="lower right")
    _save(fig, out, "ch96_cv_lag_gap.png", written)


# --------------------------------------------------------------------------
# Chapter 97: triage posterior
# --------------------------------------------------------------------------
def ch97(out: Path, written: list):
    ns = run_chapter(97, only="def posterior(prior, evidence)")
    hyps, posterior, prior = ns["HYPOTHESES"], ns["posterior"], ns["PRIOR_MISSING"]
    first, second = ns["first"], ns["second"]
    stages = [("prior", [], GREY), ("first analyst", first, ORANGE), ("both analysts", first + second, BLUE)]

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    y = np.arange(len(hyps))
    for k, (label, evidence, colour) in enumerate(stages):
        p = posterior(prior, evidence)
        vals = [p[h] for h in hyps]
        ax.barh(y + (k - 1) * 0.27, vals, 0.27, color=colour, label=label)
        for yy, v in zip(y + (k - 1) * 0.27, vals):
            ax.text(v + 0.008, yy, f"{v:.3f}", va="center", fontsize=7)
    ax.axvline(0.75, color=RED, ls="--", lw=1)
    ax.text(0.76, -0.25, "edit threshold 0.75", color=RED, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(hyps)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.08)
    ax.legend(fontsize=8, loc="center right")
    _style(ax, "probability", "", "One gap, seven hypotheses: prior and posterior after each analyst")
    _save(fig, out, "ch97_triage_posterior.png", written)


# --------------------------------------------------------------------------
# Chapter 98: shrinkage of level means
# --------------------------------------------------------------------------
def ch98(out: Path, written: list):
    ns = run_chapter(98, through="weights.insert(0")
    table, grand = ns["table"].sort_values("n", ascending=False), float(ns["grand"])
    encoders = [("bayes", BLUE, "o"), ("glm", ORANGE, "s"), ("mixed", GREEN, "^"), ("target", PURPLE, "D")]

    fig, ax = plt.subplots(figsize=(10, 4.6))
    y = np.arange(len(table))
    ax.axvline(grand, color="black", ls="--", lw=1)
    ax.text(grand, -0.75, f"grand mean {grand:.2f}", ha="center", fontsize=8)
    for i, (_, row) in enumerate(table.iterrows()):
        ax.plot([row["raw_mean"], grand], [i, i], color=GREY, lw=1, alpha=0.6)
    ax.scatter(table["raw_mean"], y, marker="x", s=70, color="black", label="raw level mean", zorder=3)
    for name, colour, marker in encoders:
        ax.scatter(table[name], y, marker=marker, s=46, color=colour, label=f"step_lencode_{name}"
                   if name != "target" else "step_target_encode", zorder=4, alpha=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{idx} (n={int(n)})" for idx, n in zip(table.index, table["n"])])
    ax.set_ylim(len(table) - 0.5, -1.0)
    ax.legend(fontsize=8, loc="upper left")
    _style(ax, "encoded value of the level (mean of y)", "",
           "Each encoder pulls a level's mean toward the grand mean")
    _save(fig, out, "ch98_encoder_shrinkage.png", written)


# --------------------------------------------------------------------------
# Chapter 99: opt_spec verbs
# --------------------------------------------------------------------------
def ch99(out: Path, written: list):
    ns = run_chapter(99, through="searched = curved.set_engine")
    shop_fit, baseline, levers = ns["shop_fit"], ns["baseline"], ns["levers"]
    base_pred = float(shop_fit.predict(pd.DataFrame([baseline]))[".pred"].iloc[0])

    # (a) one spec, three objectives
    results = [("baseline", None, base_pred, GREY), ("minimize", ns["low"], ns["low"].predicted, BLUE),
               ("target = 100", ns["hit"], ns["hit"].predicted, GREEN),
               ("maximize", ns["free_result"], ns["free_result"].predicted, ORANGE)]
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for i, (label, res, pred, colour) in enumerate(results):
        inputs = baseline if res is None else res.best_inputs
        ax.bar(i, pred, color=colour, width=0.6)
        ax.text(i, pred + 1.5, f"{pred:.2f}", ha="center", fontsize=9)
        ax.text(i, pred / 2, f"price {inputs['price']:.2f}\npromo {inputs['promo']:.2f}"
                + ("" if res is None else "\n" + res.method.replace("+", "\n+ ")), ha="center", va="center", fontsize=7.5,
                color="white")
    ax.axhline(100.0, color=GREEN, ls="--", lw=1)
    ax.set_xticks(range(len(results)))
    ax.set_xticklabels([r[0] for r in results])
    _style(ax, "objective set with set_objective()", "predicted sales",
           "One spec, three objectives: recommended inputs and prediction")
    _save(fig, out, "ch99_objectives.png", written)

    # (b) constraints in the decision space
    price = np.linspace(*levers["price"], 61)
    promo = np.linspace(*levers["promo"], 61)
    pg, mg = np.meshgrid(price, promo)
    grid = pd.DataFrame({"demand": baseline["demand"], "price": pg.ravel(), "promo": mg.ravel(),
                         "staff": baseline["staff"]})
    surface = shop_fit.predict(grid)[".pred"].to_numpy().reshape(pg.shape)
    rule = ns["rule"]
    fig, ax = plt.subplots(figsize=(8.6, 6.0))
    cs = ax.contourf(pg, mg, surface, levels=14, cmap="Blues", alpha=0.85)
    fig.colorbar(cs, ax=ax, label="predicted sales (shop_fit)")
    linear_edge = (rule["ub"] - rule["coef"]["price"] * price) / rule["coef"]["promo"]
    ax.plot(price, linear_edge, color=RED, lw=1.8, label="dict rule: promo - 2 price <= -4")
    ax.plot(price, 120.0 / price, color=PURPLE, lw=1.8, ls="--", label="callable: promo x price <= 120")
    points = [("baseline", baseline, "o", "black"), ("no constraint", ns["free_result"].best_inputs, "*", ORANGE),
              ("dict rule", ns["ruled_result"].best_inputs, "*", RED),
              ("callable (slsqp)", ns["capped_result"].best_inputs, "*", PURPLE)]
    for label, inputs, marker, colour in points:
        ax.scatter(inputs["price"], inputs["promo"], marker=marker, s=170 if marker == "*" else 60,
                   color=colour, edgecolor="white", zorder=5, clip_on=False, label=label)
    ax.set_xlim(*levers["price"])
    ax.set_ylim(*levers["promo"])
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3)
    _style(ax, "price", "promo", "Where each add_constraint() leaves the maximum")
    _save(fig, out, "ch99_constraints.png", written)

    # (c) the search trace that augment() returns
    searched = ns["searched"]
    best = searched[searched[".best"]].iloc[0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    sc = ax1.scatter(searched["price"], searched["promo"], c=searched[".pred"], cmap="viridis", s=16)
    ax1.scatter(best["price"], best["promo"], marker="*", s=220, color=RED, edgecolor="white", zorder=5,
                label=f"best: price {best['price']:.2f}, promo {best['promo']:.2f}")
    fig.colorbar(sc, ax=ax1, label=".pred")
    ax1.legend(fontsize=8, loc="lower right")
    _style(ax1, "price", "promo", f"{len(searched)} evaluations on the curved fit")
    ax2.plot(searched[".eval"], searched[".pred"], color=GREY, lw=0.6, marker=".", ms=3, label=".pred of each evaluation")
    ax2.plot(searched[".eval"], searched[".pred"].cummax(), color=BLUE, lw=1.8, label="best so far")
    ax2.axvline(best[".eval"], color=RED, ls="--", lw=1)
    ax2.legend(fontsize=8, loc="lower right")
    _style(ax2, ".eval", "predicted sales", f"Best row is evaluation {int(best['.eval'])} at {best['.pred']:.2f}")
    _save(fig, out, "ch99_search_trace.png", written)


# --------------------------------------------------------------------------
# Chapter 100: threshold choice and cumulative P&L
# --------------------------------------------------------------------------
def ch100(out: Path, written: list):
    ns = run_chapter(100, through="random_entry_baseline(res")
    grid, chosen, best_mult = ns["grid"], ns["chosen"], ns["best_mult"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
    ax1.plot(grid["mult"], grid["tune_total"], marker="o", color=BLUE, label="tuning dates")
    ax1.plot(grid["mult"], grid["hold_total"], marker="s", color=ORANGE, label="holdout dates")
    for _, r in grid.iterrows():
        ax1.text(r["mult"], r["tune_total"] + 2.5, f"n={int(r['tune_n'])}", ha="center", fontsize=7, color=BLUE)
        ax1.text(r["mult"], r["hold_total"] + 2.5, f"n={int(r['hold_n'])}", ha="center", fontsize=7, color=ORANGE)
    ax1.axvline(best_mult, color=GREY, ls="--", lw=1)
    ax1.legend(fontsize=8)
    _style(ax1, "entry threshold as a multiple of the default", "total net P&L",
           f"Threshold grid: {best_mult} is chosen on the tuning dates")

    for (name, res), colour in zip(chosen.items(), (BLUE, ORANGE)):
        ledger = res.ledger.sort_values("exit_date")
        ax2.step(ledger["exit_date"], ledger["net_pnl"].cumsum(), where="post", color=colour,
                 label=f"{name}: {len(ledger)} trades, total {ledger['net_pnl'].sum():.2f}")
    ax2.axhline(0, color="black", lw=0.8)
    ax2.legend(fontsize=8, loc="upper left")
    _style(ax2, "exit date", "cumulative net P&L", f"Ledgers at {best_mult} x the default threshold")
    _save(fig, out, "ch100_threshold_grid_and_pnl.png", written)


# --------------------------------------------------------------------------
# Chapter 101: calibration maps and the loss differential
# --------------------------------------------------------------------------
def ch101(out: Path, written: list):
    ns = run_chapter(101, through="pairs = residual_lag1(d)")
    fits, d, bt = ns["fits"], ns["d"], ns["bt"]
    dm = bt.diebold_mariano_test("full_lm", "x_only_lm")
    scores = np.linspace(0.0, 1.0, 201)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    ax1.plot([0, 1], [0, 1], color="black", ls=":", lw=1, label="no change")
    for (method, fit), colour in zip(fits.items(), (BLUE, ORANGE, GREEN)):
        ax1.plot(scores, fit.calibrator.apply_values(scores), color=colour, lw=1.8, label=method,
                 drawstyle="steps-post" if method == "isotonic" else "default")
    ax1.legend(fontsize=8, title="calibrate=", title_fontsize=8)
    _style(ax1, "raw probability from the boosted model", "calibrated probability",
           "Calibrator.apply_values for three methods")

    ax2.bar(np.arange(len(d)), d, color=np.where(d < 0, BLUE, ORANGE), width=0.8)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.axhline(d.mean(), color=RED, ls="--", lw=1.2, label=f"mean {d.mean():.2f}")
    ax2.legend(fontsize=8, loc="lower right")
    _style(ax2, "paired prediction, in date order", "squared error: full_lm minus x_only_lm",
           f"Loss differential, {len(d)} pairs: DM statistic {dm['statistic']:.2f}, p {dm['p_value']:.3f}")
    _save(fig, out, "ch101_calibration_maps_and_loss_differential.png", written)


# --------------------------------------------------------------------------
# Chapter 102: outer score and picks by tuner
# --------------------------------------------------------------------------
def ch102(out: Path, written: list):
    ns = run_chapter(102, through='runs["race_anova"] = nested_tune_race_anova')
    runs = ns["runs"]
    colours = dict(zip(runs, (GREY, BLUE, ORANGE, GREEN, PURPLE)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6))
    for i, (name, r) in enumerate(runs.items()):
        m = r.collect_metrics().set_index("metric").loc["rmse"]
        ax1.errorbar(i, m["mean"], yerr=m["std_err"], fmt="o", color=colours[name], capsize=5, ms=7)
        ax1.text(i + 0.12, m["mean"], f"{m['mean']:.4f}", va="center", fontsize=8)
    ax1.set_xticks(range(len(runs)))
    ax1.set_xticklabels(list(runs), fontsize=8)
    ax1.set_xlim(-0.5, len(runs) - 0.2)
    _style(ax1, "tuner", "outer RMSE (mean, one standard error)", "Outer score of five nested tuners, seed 7")

    markers = {"Fold01": "o", "Fold02": "s", "Fold03": "^"}
    offsets = dict(zip(runs, np.linspace(-0.02, 0.02, len(runs))))
    for name, r in runs.items():
        sel = r.collect_selections()
        for _, row in sel.iterrows():
            ax2.scatter(row["penalty"], row["mixture"] + offsets[name], marker=markers[row["outer_id"]], s=60,
                        color=colours[name], alpha=0.85, edgecolor="white")
    for name in runs:
        ax2.scatter([], [], color=colours[name], marker="o", label=name)
    for fold, marker in markers.items():
        ax2.scatter([], [], color="black", marker=marker, label=fold)
    ax2.set_xscale("log")
    ax2.legend(fontsize=7, ncol=2, loc="lower left")
    _style(ax2, "selected penalty (log scale)", "selected mixture", "Candidate each outer fold selected")
    _save(fig, out, "ch102_outer_scores_and_picks.png", written)


# --------------------------------------------------------------------------
# Chapter 103: multi-series recursive forecasts
# --------------------------------------------------------------------------
def ch103(out: Path, written: list):
    ns = run_chapter(103, through="ms_pred = ms_fit.predict(test)")
    train, test, ms_pred = ns["train"], ns["test"], ns["ms_pred"]
    scores = ns["rmse_by_store"](ms_pred)
    stores = list(ns["stores"])

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), sharex=True)
    for ax, store in zip(axes.ravel(), stores):
        hist = train[train["store"] == store].tail(28)
        actual = test[test["store"] == store]
        pred = ms_pred[ms_pred["store"] == store]
        ax.plot(hist["date"], hist["sales"], color=GREY, lw=1.2, label="training (last 28 days)")
        ax.plot(actual["date"], actual["sales"], color="black", lw=1.4, marker=".", label="test actual")
        ax.plot(pred.index, pred[".pred"], color=ORANGE, lw=1.6, marker=".", label="recursive forecast")
        ax.axvline(actual["date"].min(), color=GREY, ls=":", lw=1)
        ax.tick_params(axis="x", labelsize=8, rotation=20)
        _style(ax, "", "sales", f"{store}: RMSE {scores[store]:.2f} over {len(actual)} days")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle("One skforecast_multiseries fit, four stores", fontsize=11)
    _save(fig, out, "ch103_multiseries_forecasts.png", written)


# --------------------------------------------------------------------------
# Chapter 104: overlap
# --------------------------------------------------------------------------
def ch104(out: Path, written: list):
    prelude = ("import inspect\nimport numpy as np\nimport pandas as pd\n"
               "from py_causal import aipw_ate, overlap_plot\n")
    ns = run_chapter(104, only="def make_causal(strength", prelude=prelude)
    bins = np.linspace(0, 1, 41)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, (label, plotly_fig) in zip(axes, (("strength 0.5", ns["fig_good"]), ("strength 4.0", ns["fig_poor"]))):
        outside = []
        for trace, colour in zip(plotly_fig.data, (BLUE, ORANGE)):
            x = np.asarray(trace.x, dtype=float)
            ax.hist(x, bins=bins, color=colour, alpha=0.6, label=f"{trace.name} (n={len(x)})")
            outside.append(float(np.mean((x < 0.01) | (x > 0.99))))
        for shape in plotly_fig.layout.shapes:
            ax.axvline(shape.x0, color=RED, ls="--", lw=1)
        ax.legend(fontsize=8, loc="upper center")
        _style(ax, "propensity score e(x)", "count" if ax is axes[0] else "",
               f"{label}: share outside the trim lines {outside[0]:.2f} control, {outside[1]:.2f} treated")
    _save(fig, out, "ch104_overlap_good_vs_poor.png", written)


# --------------------------------------------------------------------------
# Chapter 105: permutation importance in two units
# --------------------------------------------------------------------------
def ch105(out: Path, written: list):
    ns = run_chapter(105, only="def pfi(metric)")
    pfi, sd = ns["pfi"], float(ns["valid"]["sales"].std())
    panels = [(None, "metric=None (default): drop in R squared", BLUE, "drop in R squared"),
              ("neg_root_mean_squared_error", "metric='neg_root_mean_squared_error': rise in RMSE", ORANGE,
               "rise in RMSE (sales units)")]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for ax, (metric, title, colour, xlabel) in zip(axes, panels):
        scores = pfi(metric)
        feats = list(scores)
        ax.barh(feats, [scores[f] for f in feats], color=colour)
        for f in feats:
            ax.text(scores[f], f, f" {scores[f]:.3f}", va="center", fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(0, max(scores.values()) * 1.2)
        _style(ax, xlabel, "", title)
    axes[1].text(0.97, 0.06, f"sd of sales in valid: {sd:.2f}", transform=axes[1].transAxes, ha="right", fontsize=8)
    _save(fig, out, "ch105_pfi_two_units.png", written)


FIGURES = {"42": ch42, "49": ch49, "95": ch95, "96": ch96, "97": ch97, "98": ch98, "99": ch99,
           "100": ch100, "101": ch101, "102": ch102, "103": ch103, "104": ch104, "105": ch105}


def main(argv: list) -> int:
    args = list(argv)
    out = DEFAULT_OUT
    if args and args[0] not in FIGURES:
        out = Path(args.pop(0))
    chapters = args or list(FIGURES)
    unknown = [c for c in chapters if c not in FIGURES]
    if unknown:
        print(f"unknown chapter(s): {unknown}; choose from {list(FIGURES)}")
        return 2
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO_ROOT)  # chapters 49 and 95 read _md/__data/*.csv by relative path
    written: list = []
    for chapter in chapters:
        FIGURES[chapter](out, written)
        print(f"chapter {chapter}: done")
    print(f"wrote {len(written)} figures to {out}:")
    for name in written:
        print("  ", name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
