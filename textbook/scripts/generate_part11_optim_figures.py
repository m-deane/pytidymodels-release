#!/usr/bin/env python3
"""Regenerate the figures for the Part XI optimisation chapters (50 and 56-62).

    python textbook/scripts/generate_part11_optim_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images. Every figure is drawn from real
py_optimize / py_parsnip calls on the refinery data the chapters build (seed
2026). Nothing is invented: curves come from fit.predict(), optima from
optimize_inputs / optimize_desirability / optimize_shared, slopes from
extract_outputs(). Matplotlib with the Agg backend, dpi=150.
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

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from py_optimize import (
    optimize_desirability,
    optimize_inputs,
    optimize_path,
    optimize_shared,
)  # noqa: E402
from py_parsnip import decision_tree, gen_additive_mod, linear_reg, rand_forest  # noqa: E402
from py_recipes import recipe  # noqa: E402
from py_workflows import workflow  # noqa: E402
from textbook.ddods_styling_guide import (
    callout_stack,
    flow_diagram,
    save as save_ddods,
)  # noqa: E402
from textbook.ddods_styling_guide.graphics.tokens import (  # noqa: E402
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_PURPLE,
    BG_AMBER,
    BG_BLUE,
    BG_LAVENDER,
    BG_MINT,
)
from textbook.ddods_styling_guide.graphics.plot_theme import apply_plot_theme  # noqa: E402

warnings.filterwarnings("ignore")

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150

BLUE = "#1f6feb"
ORANGE = "#e8710a"
GREEN = "#1a8f4c"
RED = "#c62828"
GREY = "#6b7280"
PURPLE = "#7b3fb5"
SITE_COLOURS = {"north": BLUE, "coast": ORANGE, "inland": GREEN}


# --------------------------------------------------------------------------
# Shared scenario (identical to the code block that opens each chapter)
# --------------------------------------------------------------------------
def build_scenario() -> dict:
    rng = np.random.default_rng(2026)
    n = 360
    refinery = np.repeat(["north", "coast", "inland"], n // 3)
    crack = rng.normal(18.0, 3.0, n)
    diff = rng.normal(6.0, 1.5, n)
    heavy_share = np.clip(0.30 - 0.03 * (crack - 18.0) + rng.normal(0, 0.05, n), 0.05, 0.55)
    light_share = rng.uniform(0.20, 0.40, n)
    throughput = rng.uniform(170.0, 240.0, n)
    cargoes = rng.integers(2, 9, n)
    unit_mode = rng.choice(["max_gasoline", "max_distillate"], n)
    heavy_gain = pd.Series(refinery).map({"north": 4.0, "coast": 6.0, "inland": 1.5}).to_numpy()
    distillate = (unit_mode == "max_distillate").astype(float)
    margin = (
        2.0
        + 0.55 * crack
        + 0.35 * diff * heavy_share / 0.3
        + heavy_gain * heavy_share
        + 1.5 * light_share
        + 0.03 * throughput
        - 0.0015 * (throughput - 215.0) ** 2
        - 0.12 * cargoes
        + 0.8 * distillate
        + rng.normal(0, 0.4, n)
    )
    sulphur = (
        6.0 + 28.0 * heavy_share + 0.015 * throughput + 1.5 * distillate + rng.normal(0, 0.5, n)
    )
    data = pd.DataFrame(
        {
            "refinery": refinery,
            "margin": margin,
            "sulphur": sulphur,
            "crack": crack,
            "diff": diff,
            "heavy_share": heavy_share,
            "light_share": light_share,
            "throughput": throughput,
            "cargoes": cargoes,
            "unit_mode": unit_mode,
        }
    )
    formula = (
        "margin ~ crack + diff + heavy_share + light_share + throughput" " + cargoes + unit_mode"
    )
    baseline = {
        "crack": 18.0,
        "diff": 6.0,
        "heavy_share": 0.30,
        "light_share": 0.30,
        "throughput": 200.0,
        "cargoes": 5,
        "unit_mode": "max_gasoline",
    }
    margin_fit = workflow().add_formula(formula).add_model(linear_reg()).fit(data)
    return {"data": data, "formula": formula, "baseline": baseline, "margin_fit": margin_fit}


def predict_rows(fit, rows: list[dict]) -> np.ndarray:
    return fit.predict(pd.DataFrame(rows))[".pred"].to_numpy()


def true_margin(row: dict) -> float:
    """Noise-free generator from the chapters, averaged over the three refineries."""
    gain = np.mean([4.0, 6.0, 1.5])
    return (
        2.0
        + 0.55 * row["crack"]
        + 0.35 * row["diff"] * row["heavy_share"] / 0.3
        + gain * row["heavy_share"]
        + 1.5 * row["light_share"]
        + 0.03 * row["throughput"]
        - 0.0015 * (row["throughput"] - 215.0) ** 2
        - 0.12 * row["cargoes"]
        + 0.8 * (row["unit_mode"] == "max_distillate")
    )


def style_axes(ax, xlabel: str, ylabel: str, title: str) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.25)


def save(fig, out_dir: Path, name: str) -> Path:
    path = out_dir / f"{name}.png"
    fig.tight_layout()
    fig.savefig(path, dpi=DPI, facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Chapter 50
# --------------------------------------------------------------------------
def figs_ch50(S: dict, out: Path) -> dict:
    fit, base = S["margin_fit"], S["baseline"]
    lever = {"throughput": (170.0, 240.0)}
    ts = np.linspace(170.0, 240.0, 141)
    pred = predict_rows(fit, [dict(base, throughput=t) for t in ts])
    truth = np.array([true_margin(dict(base, throughput=t)) for t in ts])
    top = optimize_inputs(fit, base, lever)
    low = optimize_inputs(fit, base, lever, objective="minimize")
    hit = optimize_inputs(fit, base, lever, objective="target", target=21.0, seed=1)
    base_pred = top.baseline_predicted

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.plot(ts, pred, color=BLUE, lw=2, label="fitted margin (linear_reg)")
    ax.plot(
        ts, truth, color=GREY, lw=1.5, ls="--", label="generator, noise-free (mean of 3 refineries)"
    )
    ax.scatter([200.0], [base_pred], color="black", zorder=5, label="baseline, 200 kb/d")
    ax.scatter(
        [top.best_inputs["throughput"]],
        [top.predicted],
        color=GREEN,
        s=70,
        zorder=5,
        marker="^",
        label=f"maximize: {top.best_inputs['throughput']:.0f} kb/d",
    )
    ax.scatter(
        [low.best_inputs["throughput"]],
        [low.predicted],
        color=RED,
        s=70,
        zorder=5,
        marker="v",
        label=f"minimize: {low.best_inputs['throughput']:.0f} kb/d",
    )
    ax.axhline(21.0, color=ORANGE, lw=1, ls=":")
    ax.scatter(
        [hit.best_inputs["throughput"]],
        [hit.predicted],
        color=ORANGE,
        s=70,
        zorder=5,
        marker="D",
        label=f"target 21: {hit.best_inputs['throughput']:.1f} kb/d",
    )
    style_axes(
        ax,
        "Crude unit throughput (kb/d)",
        "Predicted gross margin ($/bbl)",
        "One lever: the line runs to a corner",
    )
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[1]
    dist = np.abs(pred - 21.0)
    ax.plot(ts, dist, color=ORANGE, lw=2, label="|predicted margin - 21|")
    ax.scatter(
        [hit.best_inputs["throughput"]],
        [abs(hit.predicted - 21.0)],
        color=ORANGE,
        s=70,
        marker="D",
        zorder=5,
        label=f"search: {hit.best_inputs['throughput']:.1f} kb/d",
    )
    ax.scatter(
        [200.0],
        [abs(base_pred - 21.0)],
        color="black",
        zorder=5,
        label=f"baseline distance {abs(base_pred - 21.0):.3f}",
    )
    style_axes(
        ax,
        "Crude unit throughput (kb/d)",
        "Distance to target ($/bbl)",
        "objective='target': a V that a linear program cannot hold",
    )
    ax.legend(fontsize=8)
    paths = {"ch50_throughput_objectives": save(fig, out, "ch50_throughput_objectives")}

    # Worked example 5: three market months
    rows = []
    for name, market in {
        "weak": {"crack": 12.0, "diff": 4.0},
        "typical": {"crack": 18.0, "diff": 6.0},
        "strong": {"crack": 24.0, "diff": 8.0},
    }.items():
        r = optimize_inputs(fit, dict(base, **market), lever)
        rows.append((name, r.baseline_predicted, r.predicted, r.improvement))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(len(rows))
    w = 0.36
    ax.bar(x - w / 2, [r[1] for r in rows], w, color=GREY, label="baseline, 200 kb/d")
    ax.bar(x + w / 2, [r[2] for r in rows], w, color=BLUE, label="best, 240 kb/d")
    for i, r in enumerate(rows):
        ax.text(i + w / 2, r[2] + 0.3, f"+{r[3]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([r[0] for r in rows])
    ax.set_ylim(0, 31)
    style_axes(
        ax,
        "Market month (crack, differential in $/bbl: 12/4, 18/6, 24/8)",
        "Predicted gross margin ($/bbl)",
        "The market lifts the level, not the gain",
    )
    ax.legend(fontsize=8, loc="upper left")
    paths["ch50_market_months"] = save(fig, out, "ch50_market_months")
    return paths


# --------------------------------------------------------------------------
# Chapter 56
# --------------------------------------------------------------------------
def figs_ch56(S: dict, out: Path) -> dict:
    fit, base = S["margin_fit"], S["baseline"]
    paths = {}

    # Integer vs continuous target
    cont = optimize_inputs(fit, base, {"cargoes": (2, 8)}, objective="target", target=20.2, seed=3)
    integ = optimize_inputs(
        fit, base, {"cargoes": (2, 8, "integer")}, objective="target", target=20.2, seed=3
    )
    cs = np.linspace(2.0, 8.0, 121)
    pred = predict_rows(fit, [dict(base, cargoes=c) for c in cs])
    ints = np.arange(2, 9)
    pint = predict_rows(fit, [dict(base, cargoes=int(c)) for c in ints])
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.plot(cs, pred, color=BLUE, lw=2, label="fitted margin, any cargo count")
    ax.scatter(ints, pint, color=BLUE, s=40, zorder=4, label="whole cargoes (the 7 rows scored)")
    ax.axhline(20.2, color=ORANGE, ls="--", lw=1.2, label="target 20.2 $/bbl")
    c_cont = cont.best_inputs["cargoes"]
    ax.scatter(
        [c_cont],
        [cont.predicted],
        color=RED,
        s=80,
        marker="D",
        zorder=5,
        label=f"continuous: {c_cont:.2f} cargoes (not bookable)",
    )
    c_int = integ.best_inputs["cargoes"]
    ax.scatter(
        [c_int],
        [integ.predicted],
        color=GREEN,
        s=90,
        marker="*",
        zorder=5,
        label=f"integer: {c_int} cargoes, {integ.predicted:.3f}",
    )
    style_axes(
        ax,
        "Spot cargoes per month",
        "Predicted gross margin ($/bbl)",
        "The integer marker keeps the answer buyable",
    )
    ax.legend(fontsize=8, loc="upper right")
    paths["ch56_integer_target"] = save(fig, out, "ch56_integer_target")

    # Additive gains of the three levers
    g_t = optimize_inputs(fit, base, {"throughput": (170.0, 240.0)}).improvement
    g_c = optimize_inputs(fit, base, {"cargoes": (2, 8, "integer")}).improvement
    g_u = optimize_inputs(fit, base, {"unit_mode": ["max_gasoline", "max_distillate"]}).improvement
    mixed = optimize_inputs(
        fit,
        base,
        {
            "throughput": (170.0, 240.0),
            "cargoes": (2, 8, "integer"),
            "unit_mode": ["max_gasoline", "max_distillate"],
        },
    )
    steps = [
        ("baseline", mixed.baseline_predicted, None),
        ("throughput\n170-240", g_t, GREEN),
        ("cargoes\n2-8 integer", g_c, GREEN),
        ("unit mode\ndistillate", g_u, GREEN),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    level = 0.0
    for i, (lab, val, col) in enumerate(steps):
        if col is None:
            ax.bar(i, val, color=GREY)
            ax.text(i, val + 0.08, f"{val:.3f}", ha="center", fontsize=9)
            level = val
        else:
            ax.bar(i, val, bottom=level, color=col)
            ax.text(i, level + val + 0.08, f"+{val:.3f}", ha="center", fontsize=9)
            level += val
    ax.bar(4, mixed.predicted, color=BLUE)
    ax.text(4, mixed.predicted + 0.08, f"{mixed.predicted:.3f}", ha="center", fontsize=9)
    ax.set_xticks(range(5))
    ax.set_xticklabels([s[0] for s in steps] + ["joint search\n(milp)"], fontsize=9)
    ax.set_ylim(18, 25.5)
    style_axes(
        ax,
        "",
        "Predicted gross margin ($/bbl, axis starts at 18)",
        f"Single-lever gains add up to the joint gain ({mixed.improvement:.3f} $/bbl)",
    )
    paths["ch56_additive_gains"] = save(fig, out, "ch56_additive_gains")

    # Crack scenarios through fixed=
    levers = {
        "throughput": (170.0, 240.0),
        "cargoes": (2, 8, "integer"),
        "unit_mode": ["max_gasoline", "max_distillate"],
    }
    rows = []
    for c in (14.0, 18.0, 22.0):
        r = optimize_inputs(fit, base, levers, fixed={"crack": c})
        rows.append((c, r.baseline_predicted, r.predicted, r.improvement))
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    x = np.arange(3)
    ax.bar(x - 0.18, [r[1] for r in rows], 0.36, color=GREY, label="baseline_predicted")
    ax.bar(x + 0.18, [r[2] for r in rows], 0.36, color=BLUE, label="best predicted")
    for i, r in enumerate(rows):
        ax.text(i + 0.18, r[2] + 0.3, f"+{r[3]:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"crack {r[0]:.0f}" for r in rows])
    ax.set_ylim(0, 31)
    style_axes(
        ax,
        "Scenario set with fixed={'crack': ...} ($/bbl)",
        "Predicted gross margin ($/bbl)",
        "fixed= moves the level; the recommendation and gain stay put",
    )
    ax.legend(fontsize=8, loc="upper left")
    paths["ch56_fixed_crack_scenarios"] = save(fig, out, "ch56_fixed_crack_scenarios")
    return paths


# --------------------------------------------------------------------------
# Chapter 57
# --------------------------------------------------------------------------
def figs_ch57(S: dict, out: Path) -> dict:
    fit, base = S["margin_fit"], S["baseline"]
    dv = {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40), "throughput": (170.0, 240.0)}
    slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}
    coker = lambda row: row["heavy_share"] * row["throughput"] - 60.0  # noqa: E731
    free = optimize_inputs(fit, base, dv)
    budget = optimize_inputs(fit, base, dv, constraints=slate)
    paths = {}

    # Feasible region in the heavy x light plane (throughput at the 240 answer)
    hs = np.linspace(0.05, 0.55, 101)
    ls = np.linspace(0.20, 0.40, 61)
    H, L = np.meshgrid(hs, ls)
    rows = [
        dict(base, heavy_share=h, light_share=l, throughput=240.0)
        for h, l in zip(H.ravel(), L.ravel())
    ]
    Z = predict_rows(fit, rows).reshape(H.shape)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    cs = ax.contourf(H, L, Z, levels=14, cmap="viridis", alpha=0.85)
    fig.colorbar(cs, ax=ax, label="Predicted margin at 240 kb/d ($/bbl)")
    ax.fill_between(
        hs,
        0.70 - hs,
        0.45,
        where=(0.70 - hs) < 0.45,
        color="white",
        alpha=0.75,
        hatch="//",
        edgecolor=RED,
        label="infeasible: heavy + light > 0.70",
    )
    ax.plot(hs, 0.70 - hs, color=RED, lw=2)
    ax.scatter(
        [base["heavy_share"]],
        [base["light_share"]],
        color="black",
        zorder=5,
        label="baseline (0.30, 0.30)",
    )
    ax.scatter(
        [free.best_inputs["heavy_share"]],
        [free.best_inputs["light_share"]],
        color="white",
        edgecolor="black",
        s=90,
        marker="X",
        zorder=5,
        label=f"no budget: {free.predicted:.2f} (95% of intake)",
    )
    ax.scatter(
        [budget.best_inputs["heavy_share"]],
        [budget.best_inputs["light_share"]],
        color=ORANGE,
        edgecolor="black",
        s=110,
        marker="*",
        zorder=6,
        label=f"with budget: {budget.predicted:.2f}",
    )
    ax.set_xlim(0.04, 0.57)
    ax.set_ylim(0.19, 0.42)
    style_axes(
        ax,
        "Heavy crude share of intake",
        "Light crude share of intake",
        "The slate budget cuts the corner off the search box",
    )
    ax.legend(fontsize=7.5, loc="lower left")
    paths["ch57_slate_feasible_region"] = save(fig, out, "ch57_slate_feasible_region")

    # Coker hyperbola in the heavy x throughput plane (light share at its 0.40 answer)
    hs2 = np.linspace(0.05, 0.55, 101)
    ts2 = np.linspace(170.0, 240.0, 71)
    H2, T2 = np.meshgrid(hs2, ts2)
    rows = [
        dict(base, heavy_share=h, light_share=0.40, throughput=t)
        for h, t in zip(H2.ravel(), T2.ravel())
    ]
    Z2 = predict_rows(fit, rows).reshape(H2.shape)
    coked = optimize_inputs(fit, base, dv, constraints=[slate, coker], seed=11)
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    cs = ax.contourf(H2, T2, Z2, levels=14, cmap="viridis", alpha=0.85)
    fig.colorbar(cs, ax=ax, label="Predicted margin at light share 0.40 ($/bbl)")
    hh = np.linspace(0.05, 0.55, 300)
    tt = 60.0 / hh
    ax.fill_between(
        hh,
        np.minimum(tt, 240.0),
        240.0,
        where=tt < 240.0,
        color="white",
        alpha=0.75,
        hatch="//",
        edgecolor=RED,
        label="infeasible: heavy x throughput > 60 kb/d",
    )
    ax.plot(hh[tt <= 240.0], tt[tt <= 240.0], color=RED, lw=2)
    ax.scatter(
        [base["heavy_share"]],
        [base["throughput"]],
        color="black",
        zorder=5,
        label="baseline (on the limit, 60 kb/d)",
    )
    b = coked.best_inputs
    ax.scatter(
        [b["heavy_share"]],
        [b["throughput"]],
        color=ORANGE,
        edgecolor="black",
        s=110,
        marker="*",
        zorder=6,
        label=f"callable answer: heavy {b['heavy_share']:.2f}",
    )
    ax.set_xlim(0.04, 0.56)
    ax.set_ylim(168.0, 242.0)
    style_axes(
        ax,
        "Heavy crude share of intake",
        "Throughput (kb/d)",
        "A product of two levers: the coker limit is a curve",
    )
    ax.legend(fontsize=7.5, loc="lower left")
    paths["ch57_coker_curve"] = save(fig, out, "ch57_coker_curve")

    # Every row the evolutionary search scored
    h = coked.history
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    inf = h[~h["feasible"]]
    fea = h[h["feasible"]]
    ax.scatter(
        inf["heavy_share"],
        inf["throughput"],
        s=14,
        color=RED,
        alpha=0.5,
        label=f"infeasible ({len(inf)} rows)",
    )
    ax.scatter(
        fea["heavy_share"],
        fea["throughput"],
        s=14,
        color=GREEN,
        alpha=0.5,
        label=f"feasible ({len(fea)} rows)",
    )
    ax.plot(
        hh[tt <= 240.0],
        tt[tt <= 240.0],
        color="black",
        lw=1.2,
        ls="--",
        label="coker limit (60 kb/d)",
    )
    ax.scatter(
        [b["heavy_share"]],
        [b["throughput"]],
        color=ORANGE,
        edgecolor="black",
        s=130,
        marker="*",
        zorder=6,
        label="returned answer",
    )
    ax.set_xlim(0.04, 0.56)
    ax.set_ylim(168.0, 242.0)
    style_axes(
        ax,
        "Heavy crude share of intake",
        "Throughput (kb/d)",
        f"history: {len(h)} evaluations, about a quarter the plant could not run",
    )
    ax.legend(fontsize=8, loc="lower left")
    paths["ch57_search_history_feasibility"] = save(fig, out, "ch57_search_history_feasibility")
    return paths


# --------------------------------------------------------------------------
# Chapter 58
# --------------------------------------------------------------------------
def figs_ch58(S: dict, out: Path) -> dict:
    data, formula, base, margin_fit = S["data"], S["formula"], S["baseline"], S["margin_fit"]
    lever = {"throughput": (170.0, 240.0)}
    quad_fit = (
        workflow().add_formula(formula + " + I(throughput**2)").add_model(linear_reg()).fit(data)
    )
    forest_fit = (
        workflow()
        .add_formula(formula)
        .add_model(rand_forest(trees=200).set_mode("regression"))
        .fit(data)
    )
    tree_fit = (
        workflow()
        .add_formula(formula)
        .add_model(decision_tree(tree_depth=4).set_mode("regression"))
        .fit(data)
    )
    ts = np.linspace(170.0, 240.0, 141)
    paths = {}

    fits = [
        ("linear_reg (straight line)", margin_fit, GREEN),
        ("linear_reg + throughput squared", quad_fit, BLUE),
        ("rand_forest, 200 trees", forest_fit, ORANGE),
        ("decision_tree, depth 4", tree_fit, PURPLE),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    results = {}
    for ax, (label, fit, col) in zip(axes.ravel(), fits):
        pred = predict_rows(fit, [dict(base, throughput=t) for t in ts])
        res = optimize_inputs(fit, base, lever, seed=1)
        results[label] = res
        ax.plot(ts, pred, color=col, lw=2)
        ax.scatter([200.0], [res.baseline_predicted], color="black", zorder=5, label="baseline")
        ax.scatter(
            [res.best_inputs["throughput"]],
            [res.predicted],
            color=RED,
            s=90,
            marker="*",
            zorder=6,
            label=f"{res.best_inputs['throughput']:.1f} kb/d, {res.method}, "
            f"{res.n_evals} evals",
        )
        style_axes(ax, "Throughput (kb/d)", "Predicted margin ($/bbl)", label)
        ax.legend(fontsize=7.5, loc="lower right")
    paths["ch58_four_fits_optima"] = save(fig, out, "ch58_four_fits_optima")

    # The affine check: slopes at the 25% and 75% points
    def slope_at(fit, x, step=3.5):
        rows = [dict(base, throughput=x), dict(base, throughput=x + step)]
        p = predict_rows(fit, rows)
        return (p[1] - p[0]) / step

    pts = [187.5, 222.5]
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    for i, (name, fit, col) in enumerate(
        [("linear", margin_fit, GREEN), ("quadratic", quad_fit, BLUE)]
    ):
        vals = [slope_at(fit, x) for x in pts]
        ax.bar(np.array([0, 1]) + (i - 0.5) * 0.36, vals, 0.36, color=col, label=name)
        for j, v in enumerate(vals):
            ax.text(j + (i - 0.5) * 0.36, v + 0.003, f"{v:.5f}", ha="center", fontsize=8)
    ax.set_ylim(0, 0.125)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["25% point\n(187.5 kb/d)", "75% point\n(222.5 kb/d)"])
    style_axes(
        ax,
        "",
        "Slope of predicted margin ($/bbl per kb/d)",
        "The affine check: equal slopes mean linprog, unequal means search",
    )
    ax.legend(fontsize=8)
    paths["ch58_affine_check_slopes"] = save(fig, out, "ch58_affine_check_slopes")

    # Where the evolutionary search looked on the quadratic fit
    res = optimize_inputs(quad_fit, base, lever, seed=1)
    h = res.history
    pred = predict_rows(quad_fit, [dict(base, throughput=t) for t in ts])
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.plot(ts, pred, color=BLUE, lw=2, label="fitted curve")
    ax.scatter(
        h["throughput"],
        h["predicted"],
        s=12,
        color=ORANGE,
        alpha=0.55,
        label=f"{len(h)} logged evaluations",
    )
    ax.scatter(
        [res.best_inputs["throughput"]],
        [res.predicted],
        color=RED,
        s=110,
        marker="*",
        zorder=6,
        label=f"answer {res.best_inputs['throughput']:.3f} kb/d",
    )
    style_axes(
        ax,
        "Throughput (kb/d)",
        "Predicted margin ($/bbl)",
        "Differential evolution crowds in on the peak",
    )
    ax.legend(fontsize=8, loc="lower right")
    paths["ch58_search_evaluations"] = save(fig, out, "ch58_search_evaluations")

    # Logged evaluations from the chapter's own calls. Heights are n_evals.
    train = data.drop(columns=["refinery", "sulphur"])
    norm_fit = (
        workflow()
        .add_recipe(recipe(train, formula).step_normalize(["throughput", "crack"]))
        .add_model(linear_reg())
        .fit(train)
    )
    log_fit = (
        workflow()
        .add_recipe(recipe(train, formula).step_log(["throughput"], inplace=True))
        .add_model(linear_reg())
        .fit(train)
    )
    mixed = {
        "throughput": (170.0, 240.0),
        "cargoes": (2, 8, "integer"),
        "unit_mode": ["max_gasoline", "max_distillate"],
    }
    counts = [
        ("linear", optimize_inputs(margin_fit, base, lever, seed=1).n_evals, True),
        ("normalize", optimize_inputs(norm_fit, base, lever, seed=1).n_evals, True),
        ("step_log", optimize_inputs(log_fit, base, lever, seed=1).n_evals, False),
        ("quadratic", optimize_inputs(quad_fit, base, lever, seed=1).n_evals, False),
        ("forest", results["rand_forest, 200 trees"].n_evals, True),
        ("tree", results["decision_tree, depth 4"].n_evals, True),
        (
            "forced search",
            optimize_inputs(
                margin_fit, base, lever, method="differential_evolution", seed=1
            ).n_evals,
            False,
        ),
        (
            "3 levers auto",
            optimize_inputs(margin_fit, base, mixed, method="auto", seed=7).n_evals,
            True,
        ),
        (
            "3 levers search",
            optimize_inputs(
                margin_fit, base, mixed, method="differential_evolution", seed=7
            ).n_evals,
            False,
        ),
        (
            "pinned cargoes",
            optimize_inputs(
                margin_fit,
                base,
                {"throughput": (170.0, 240.0), "cargoes": (5, 5, "integer")},
                seed=1,
            ).n_evals,
            False,
        ),
    ]
    backup = dict(plt.rcParams)
    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(9.2, 4.6))
    colours = ["#4caf50" if exact else "#ff9800" for _label, _n, exact in counts]
    ax.barh([c[0] for c in counts][::-1], [c[1] for c in counts][::-1], color=colours[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("Logged evaluations")
    ax.set_title("Exact paths log 2 rows. Searches log 151 or more.")
    paths["ch58_evaluation_cost"] = save(fig, out, "ch58_evaluation_cost")
    plt.rcParams.update(backup)
    return paths, results


# --------------------------------------------------------------------------
# Chapter 59
# --------------------------------------------------------------------------
def figs_ch59(S: dict, out: Path) -> dict:
    data, base, margin_fit = S["data"], S["baseline"], S["margin_fit"]
    short_fit = (
        workflow()
        .add_formula("margin ~ heavy_share + light_share + throughput + cargoes + unit_mode")
        .add_model(linear_reg())
        .fit(data)
    )
    full_c = margin_fit.extract_outputs()[1].set_index("variable")
    short_c = short_fit.extract_outputs()[1].set_index("variable")
    paths = {}

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    ax = axes[0]
    ax.scatter(data["crack"], data["heavy_share"], s=12, alpha=0.5, color=GREY)
    m, b0 = np.polyfit(data["crack"], data["heavy_share"], 1)
    xs = np.linspace(data["crack"].min(), data["crack"].max(), 50)
    ax.plot(xs, m * xs + b0, color=RED, lw=2)
    r = data["crack"].corr(data["heavy_share"])
    style_axes(
        ax,
        "3-2-1 crack spread ($/bbl)",
        "Heavy crude share of intake",
        f"The confounder: correlation {r:.3f} in the sample",
    )
    ax = axes[1]
    vals = [full_c.loc["heavy_share", "coefficient"], short_c.loc["heavy_share", "coefficient"]]
    errs = [
        1.96 * full_c.loc["heavy_share", "std_error"],
        1.96 * short_c.loc["heavy_share", "std_error"],
    ]
    ax.bar([0, 1], vals, yerr=errs, color=[GREEN, RED], capsize=6)
    for i, v in enumerate(vals):
        ax.text(
            i,
            v / 2,
            f"{v:.2f}",
            ha="center",
            va="center",
            color="white",
            fontsize=12,
            fontweight="bold",
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["full formula\n(crack, diff in)", "short formula\n(crack, diff left out)"])
    style_axes(ax, "", "Slope ($/bbl per unit of share, 95% CI)", "Same lever, opposite sign")
    paths["ch59_confounded_slope"] = save(fig, out, "ch59_confounded_slope")

    # Predicted margin along heavy share, with each fit's recommended end
    one = {"heavy_share": (0.05, 0.55)}
    hs = np.linspace(0.05, 0.55, 101)
    full_res = optimize_inputs(margin_fit, base, one, expected_signs={"heavy_share": 1})
    short_res = optimize_inputs(short_fit, base, one, expected_signs={"heavy_share": 1})
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(
        hs,
        predict_rows(margin_fit, [dict(base, heavy_share=h) for h in hs]),
        color=GREEN,
        lw=2,
        label="full fit",
    )
    ax.plot(
        hs,
        predict_rows(short_fit, [dict(base, heavy_share=h) for h in hs]),
        color=RED,
        lw=2,
        label="short fit (crack left out)",
    )
    ax.plot(
        hs,
        [true_margin(dict(base, heavy_share=h)) for h in hs],
        color=GREY,
        lw=1.5,
        ls="--",
        label="generator, noise-free",
    )
    ax.scatter(
        [0.30], [full_res.baseline_predicted], color="black", zorder=5, label="baseline, heavy 0.30"
    )
    ax.scatter(
        [full_res.best_inputs["heavy_share"]],
        [full_res.predicted],
        color=GREEN,
        s=110,
        marker="*",
        edgecolor="black",
        zorder=6,
        label=f"full fit picks {full_res.best_inputs['heavy_share']:.2f} " f"({full_res.method})",
    )
    ax.scatter(
        [short_res.best_inputs["heavy_share"]],
        [short_res.predicted],
        color=RED,
        s=110,
        marker="*",
        edgecolor="black",
        zorder=6,
        label=f"short fit picks {short_res.best_inputs['heavy_share']:.2f} "
        f"({short_res.method}; sign_check flags it)",
    )
    style_axes(
        ax,
        "Heavy crude share of intake",
        "Predicted gross margin ($/bbl)",
        "Two fits, opposite recommendations; only the sign check objects",
    )
    ax.legend(fontsize=7.5, loc="lower right")
    paths["ch59_two_fits_opposite_moves"] = save(fig, out, "ch59_two_fits_opposite_moves")
    return paths


# --------------------------------------------------------------------------
# Chapter 60
# --------------------------------------------------------------------------
def figs_ch60(S: dict, out: Path) -> dict:
    data, formula, base = S["data"], S["formula"], S["baseline"]
    nested = (
        workflow()
        .add_formula(formula)
        .add_model(linear_reg())
        .fit_nested(data, group_col="refinery", per_group_prep=False)
    )
    names = nested.group_names
    margin_fit = S["margin_fit"]
    paths = {}

    coefs = {g: nested.group_fits[g].extract_outputs()[1].set_index("variable") for g in names}
    pooled = margin_fit.extract_outputs()[1].set_index("variable")
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    vals = [coefs[g].loc["heavy_share", "coefficient"] for g in names]
    errs = [1.96 * coefs[g].loc["heavy_share", "std_error"] for g in names]
    ax.bar(range(3), vals, yerr=errs, capsize=6, color=[SITE_COLOURS[g] for g in names])
    ax.axhline(
        pooled.loc["heavy_share", "coefficient"],
        color="black",
        ls="--",
        lw=1.3,
        label=f"pooled fit: {pooled.loc['heavy_share', 'coefficient']:.2f}",
    )
    for i, v in enumerate(vals):
        ax.text(i, 0.4, f"{v:.2f}", ha="center", color="white", fontsize=10)
    ax.set_xticks(range(3))
    ax.set_xticklabels(names)
    style_axes(
        ax,
        "Refinery",
        "Heavy share slope ($/bbl per unit, 95% CI)",
        "One slope per site, wide intervals, pooled fit in between",
    )
    ax.legend(fontsize=8)
    paths["ch60_site_heavy_slopes"] = save(fig, out, "ch60_site_heavy_slopes")

    # Per-site throughput optima on the quadratic nested fit
    quad_nested = (
        workflow()
        .add_formula(formula + " + I(throughput**2)")
        .add_model(linear_reg())
        .fit_nested(data, group_col="refinery", per_group_prep=False)
    )
    qres = optimize_inputs(quad_nested, base, {"throughput": (170.0, 240.0)}, seed=1)
    ts = np.linspace(170.0, 240.0, 141)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    for g in names:
        pred = (
            quad_nested.group_fits[g]
            .predict(pd.DataFrame([dict(base, throughput=t) for t in ts]))[".pred"]
            .to_numpy()
        )
        ax.plot(ts, pred, color=SITE_COLOURS[g], lw=2)
        row = qres.by_group[qres.by_group["group"] == g].iloc[0]
        ax.scatter(
            [row["value"]],
            [row["predicted"]],
            color=SITE_COLOURS[g],
            s=110,
            marker="*",
            edgecolor="black",
            zorder=6,
            label=f"{g}: {row['value']:.1f} kb/d (gain {row['improvement']:.3f})",
        )
        ax.scatter([200.0], [row["baseline_predicted"]], color=SITE_COLOURS[g], s=30, zorder=5)
    style_axes(
        ax,
        "Throughput (kb/d)",
        "Predicted margin ($/bbl); dots mark the 200 kb/d baseline",
        "Curved per-site fits peak at different rates",
    )
    ax.legend(fontsize=8, loc="lower right")
    paths["ch60_site_throughput_optima"] = save(fig, out, "ch60_site_throughput_optima")

    # Independent searches vs the shared heavy-crude cap
    dv = {"heavy_share": (0.05, 0.55), "light_share": (0.20, 0.40), "throughput": (170.0, 240.0)}
    slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}
    res = optimize_inputs(nested, base, dv, constraints=slate, expected_signs={"heavy_share": 1})
    heavy = res.by_group.query("variable == 'heavy_share'").set_index("group")["value"]
    indep = (heavy.loc[names] * 240.0).to_numpy()
    capped = optimize_shared(
        nested,
        base,
        {"heavy_share": (0.05, 0.50)},
        shared_constraints={"coef": {"heavy_share": 1.0}, "ub": 0.90},
        fixed={"light_share": 0.20, "throughput": 240.0},
        seed=1,
    )
    cap_vals = np.array([capped.best_inputs[g]["heavy_share"] * 240.0 for g in names])
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    x = np.arange(3)
    ax.bar(
        x - 0.19, indep, 0.38, color=GREY, label=f"independent searches (total {indep.sum():.0f})"
    )
    ax.bar(
        x + 0.19,
        cap_vals,
        0.38,
        color=[SITE_COLOURS[g] for g in names],
        label=f"optimize_shared, cap 216 (total {cap_vals.sum():.0f})",
    )
    for i in range(3):
        ax.text(i + 0.19, cap_vals[i] + 2, f"{cap_vals[i]:.0f}", ha="center", fontsize=9)
        ax.text(i - 0.19, indep[i] + 2, f"{indep[i]:.0f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 145)
    style_axes(
        ax,
        "Refinery",
        "Heavy crude requested (kb/d)",
        "A shared terminal cap sends heavy crude to the steepest slope",
    )
    ax.legend(fontsize=8, loc="upper right")
    paths["ch60_shared_heavy_cap"] = save(fig, out, "ch60_shared_heavy_cap")
    return paths


# --------------------------------------------------------------------------
# Chapter 61
# --------------------------------------------------------------------------
def ramp(y, goal, low, high, exponent=1.0, target=None):
    if goal == "maximize":
        return 0.0 if y <= low else 1.0 if y >= high else ((y - low) / (high - low)) ** exponent
    if goal == "minimize":
        return 1.0 if y <= low else 0.0 if y >= high else ((high - y) / (high - low)) ** exponent
    if y <= low or y >= high:
        return 0.0
    if y <= target:
        return ((y - low) / (target - low)) ** exponent
    return ((high - y) / (high - target)) ** exponent


def composite(d, w=None):
    w = w or {k: 1.0 for k in d}
    if any(w[k] > 0 and d[k] <= 0 for k in d):
        return 0.0
    return float(np.exp(sum(w[k] * np.log(d[k]) for k in d) / sum(w.values())))


def figs_ch61(S: dict, out: Path) -> dict:
    data, base, margin_fit = S["data"], S["baseline"], S["margin_fit"]
    sulphur_fit = (
        workflow()
        .add_formula("sulphur ~ heavy_share + light_share + throughput + unit_mode")
        .add_model(linear_reg())
        .fit(data)
    )
    fits = {"margin": margin_fit, "sulphur": sulphur_fit}
    slate = {"coef": {"heavy_share": 1.0, "light_share": 1.0}, "ub": 0.70}
    dv_slate = {
        "heavy_share": (0.05, 0.55),
        "light_share": (0.20, 0.40),
        "throughput": (170.0, 240.0),
    }
    levers = {**dv_slate, "unit_mode": ["max_gasoline", "max_distillate"]}
    des = {
        "margin": {"goal": "maximize", "low": 20.0, "high": 25.0},
        "sulphur": {"goal": "minimize", "low": 15.0, "high": 22.0},
    }
    paths = {}

    def resp(row):
        f = pd.DataFrame([row])
        return {k: float(fit.predict(f)[".pred"].iloc[0]) for k, fit in fits.items()}

    res = optimize_desirability(fits, des, base, levers, constraints=slate, seed=5)
    best_row = {**base, **res.best_inputs}
    r0, r1 = resp(base), resp(best_row)

    # Ramps with the baseline and the recommended point
    aim = {"goal": "target", "low": 20.0, "target": 23.0, "high": 25.0}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    ax = axes[0]
    ys = np.linspace(17.0, 27.0, 300)
    ax.plot(
        ys,
        [ramp(y, **des["margin"]) for y in ys],
        color=BLUE,
        lw=2,
        label="maximize, low 20, high 25",
    )
    ax.plot(
        ys,
        [ramp(y, **aim) for y in ys],
        color=PURPLE,
        lw=2,
        ls="--",
        label="goal='target', target 23 (used later)",
    )
    ax.scatter(
        [r0["margin"]],
        [ramp(r0["margin"], **des["margin"])],
        color="black",
        zorder=5,
        label=f"baseline {r0['margin']:.2f}",
    )
    style_axes(ax, "Gross margin ($/bbl)", "Desirability (0 to 1)", "Margin ramps")
    ax.legend(fontsize=8, loc="upper left")
    ax = axes[1]
    ys = np.linspace(12.0, 25.0, 300)
    ax.plot(
        ys,
        [ramp(y, **des["sulphur"]) for y in ys],
        color=GREEN,
        lw=2,
        label="minimize, low 15, high 22",
    )
    ax.scatter(
        [r0["sulphur"]],
        [ramp(r0["sulphur"], **des["sulphur"])],
        color="black",
        zorder=5,
        label=f"baseline {r0['sulphur']:.2f}",
    )
    style_axes(ax, "Diesel pool sulphur (ppm)", "Desirability (0 to 1)", "Sulphur ramp")
    ax.legend(fontsize=8, loc="lower left")
    paths["ch61_ramps"] = save(fig, out, "ch61_ramps")

    # Composite along heavy share, other levers at the recommended values
    hs = np.linspace(0.0, 0.45, 181)
    rows = [{**best_row, "heavy_share": h} for h in hs]
    m = predict_rows(margin_fit, rows)
    s = predict_rows(sulphur_fit, rows)
    dm = np.array([ramp(v, **des["margin"]) for v in m])
    ds = np.array([ramp(v, **des["sulphur"]) for v in s])
    comp = np.array([composite({"margin": a, "sulphur": b}) for a, b in zip(dm, ds)])
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    ax.plot(hs, dm, color=BLUE, lw=1.8, label="margin ramp")
    ax.plot(hs, ds, color=GREEN, lw=1.8, label="sulphur ramp")
    ax.plot(hs, comp, color="black", lw=2.6, label="composite (geometric mean)")
    ax.axvline(res.best_inputs["heavy_share"], color=RED, ls="--", lw=1.2)
    ax.scatter(
        [res.best_inputs["heavy_share"]],
        [res.predicted],
        color=RED,
        s=110,
        marker="*",
        zorder=6,
        label=f"search: heavy {res.best_inputs['heavy_share']:.3f}, composite "
        f"{res.predicted:.4f}",
    )
    style_axes(
        ax,
        "Heavy crude share (other levers at their recommended values)",
        "Desirability (0 to 1)",
        "Heavy crude pays the margin ramp and costs the sulphur ramp",
    )
    ax.set_ylim(-0.05, 1.55)
    ax.legend(fontsize=8, loc="upper left")
    paths["ch61_composite_vs_heavy"] = save(fig, out, "ch61_composite_vs_heavy")

    # Weights/exponents: where each run lands in margin-sulphur space
    def run(label, d=des, w=None):
        r = optimize_desirability(fits, d, base, levers, weights=w, constraints=slate, seed=5)
        rr = resp({**base, **r.best_inputs})
        return label, r.best_inputs["heavy_share"], rr["margin"], rr["sulphur"], r.predicted

    cubed = {**des, "sulphur": {**des["sulphur"], "exponent": 3.0}}
    runs = [
        run("equal"),
        run("sulphur x3", w={"margin": 1.0, "sulphur": 3.0}),
        run("margin x3", w={"margin": 3.0, "sulphur": 1.0}),
        run("sulphur exponent 3", d=cubed),
    ]
    hs2 = np.linspace(0.0, 0.55, 111)
    rows = [{**best_row, "heavy_share": h} for h in hs2]
    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    ax.plot(
        predict_rows(sulphur_fit, rows),
        predict_rows(margin_fit, rows),
        color=GREY,
        lw=2,
        label="heavy share swept 0 to 0.55",
    )
    merged: dict = {}
    for lab, h, mv, sv, comp_v in runs:
        merged.setdefault((round(h, 3), round(mv, 3), round(sv, 3)), []).append(lab)
    offsets = [(-120, 28), (25, -40), (-30, 30)]
    for k, ((h, mv, sv), labs) in enumerate(merged.items()):
        ax.scatter([sv], [mv], s=80, zorder=5, color=BLUE, edgecolor="black")
        ax.annotate(
            " / ".join(labs) + f"\nheavy {h:.3f}",
            (sv, mv),
            textcoords="offset points",
            xytext=offsets[k % 3],
            fontsize=8,
            arrowprops={"arrowstyle": "-", "color": GREY},
        )
    ax.axvspan(22, ax.get_xlim()[1] + 5, color=RED, alpha=0.08)
    ax.axhspan(ax.get_ylim()[0] - 5, 20, color=RED, alpha=0.08)
    ax.axvline(22, color=RED, lw=0.8, ls=":")
    ax.axhline(20, color=RED, lw=0.8, ls=":")
    ax.text(21.9, 17.1, "sulphur ramp = 0 beyond 22 ppm", ha="right", fontsize=7.5, color=RED)
    ax.text(10.3, 19.8, "margin ramp = 0 below 20", fontsize=7.5, color=RED, va="top")
    ax.set_xlim(10.0, 26.0)
    ax.set_ylim(16.5, 26.0)
    style_axes(
        ax,
        "Diesel pool sulphur (ppm)",
        "Gross margin ($/bbl)",
        "Weights and exponents pick a point on one trade-off line",
    )
    ax.legend(fontsize=8, loc="upper left")
    paths["ch61_weights_tradeoff"] = save(fig, out, "ch61_weights_tradeoff")

    # The thin sliver where the tight sulphur window scores above zero
    tight = {**des, "sulphur": {"goal": "minimize", "low": 10.0, "high": 12.0}}
    hg = np.linspace(0.05, 0.55, 126)
    lg = np.linspace(0.20, 0.40, 81)
    HG, LG = np.meshgrid(hg, lg)
    grid_rows = [
        {**base, "heavy_share": h, "light_share": l, "throughput": 240.0}
        for h, l in zip(HG.ravel(), LG.ravel())
    ]
    gm = predict_rows(margin_fit, grid_rows)
    gs = predict_rows(sulphur_fit, grid_rows)
    C = np.array(
        [
            composite(
                {"margin": ramp(a, **tight["margin"]), "sulphur": ramp(b, **tight["sulphur"])}
            )
            for a, b in zip(gm, gs)
        ]
    ).reshape(HG.shape)
    rz = optimize_desirability(fits, tight, base, levers, constraints=slate, seed=5)
    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    im = ax.pcolormesh(HG, LG, C, cmap="viridis", vmin=0.0, shading="auto")
    fig.colorbar(im, ax=ax, label="Composite desirability, sulphur window 10-12 ppm")
    ax.plot(hg, 0.70 - hg, color=RED, lw=1.5, ls="--", label="slate budget: heavy + light = 0.70")
    ax.scatter(
        [base["heavy_share"]],
        [base["light_share"]],
        color="white",
        edgecolor="black",
        zorder=5,
        label="baseline: composite 0",
    )
    ax.scatter(
        [rz.best_inputs["heavy_share"]],
        [rz.best_inputs["light_share"]],
        color="black",
        marker="x",
        s=80,
        zorder=6,
        label=f"search returned (composite {rz.predicted:.0f})",
    )
    ax.set_xlim(0.05, 0.55)
    ax.set_ylim(0.20, 0.40)
    style_axes(
        ax,
        "Heavy crude share of intake",
        "Light crude share of intake",
        "Throughput 240 kb/d, gasoline mode: nearly everything scores zero",
    )
    ax.legend(fontsize=7.5, loc="upper right")
    paths["ch61_zero_sliver"] = save(fig, out, "ch61_zero_sliver")
    return paths, runs


# --------------------------------------------------------------------------
# Chapter 62
# --------------------------------------------------------------------------
def figs_ch62(S: dict, out: Path) -> dict:
    data, formula, base, margin_fit = S["data"], S["formula"], S["baseline"], S["margin_fit"]
    quad_fit = (
        workflow().add_formula(formula + " + I(throughput**2)").add_model(linear_reg()).fit(data)
    )
    ts = np.linspace(170.0, 320.0, 151)
    lin = predict_rows(margin_fit, [dict(base, throughput=t) for t in ts])
    quad = predict_rows(quad_fit, [dict(base, throughput=t) for t in ts])
    truth = np.array([true_margin(dict(base, throughput=t)) for t in ts])
    lo, hi = data["throughput"].min(), data["throughput"].max()
    wide = {"throughput": (170.0, 320.0)}
    r_lin = optimize_inputs(margin_fit, base, wide)
    r_quad = optimize_inputs(quad_fit, base, wide, seed=1)

    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    ax.axvspan(lo, hi, color=GREEN, alpha=0.10, label=f"training range {lo:.0f}-{hi:.0f} kb/d")
    ax.plot(ts, lin, color=GREEN, lw=2, label="linear fit")
    ax.plot(ts, quad, color=BLUE, lw=2, label="quadratic fit")
    ax.plot(
        ts,
        truth,
        color=GREY,
        lw=1.5,
        ls="--",
        label="generator, noise-free (same formula as ch. 50)",
    )
    ax.scatter(
        [r_lin.best_inputs["throughput"]],
        [r_lin.predicted],
        color=RED,
        s=110,
        marker="*",
        zorder=6,
        label=f"linear search: {r_lin.best_inputs['throughput']:.0f} kb/d, "
        f"{r_lin.predicted:.2f}",
    )
    ax.scatter(
        [r_quad.best_inputs["throughput"]],
        [r_quad.predicted],
        color=BLUE,
        s=110,
        marker="*",
        edgecolor="black",
        zorder=6,
        label=f"quadratic search: {r_quad.best_inputs['throughput']:.1f} kb/d",
    )
    style_axes(
        ax,
        "Throughput (kb/d)",
        "Predicted gross margin ($/bbl)",
        "Past the data the formula, not the data, decides",
    )
    ax.legend(fontsize=7.5, loc="lower left")
    return {"ch62_extrapolation": save(fig, out, "ch62_extrapolation")}


def replay_before(chapter: str, token: str, namespace: dict) -> None:
    """Run earlier python fences of a chapter into ``namespace``, silently.

    A fence is earlier when it does not contain ``token``. Lines that call
    this function are skipped, so a fence does not replay itself.
    """
    import contextlib
    import io
    import re

    text = Path(chapter).read_text(encoding="utf-8")
    fence = re.compile(r"^```python[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)
    for match in fence.finditer(text):
        src = match.group(1)
        if token in src:
            break
        kept = [
            line
            for line in src.splitlines()
            if "replay_before" not in line and not line.startswith("# FENCE-")
        ]
        body = "\n".join(kept).strip()
        if not body:
            continue
        with contextlib.redirect_stdout(io.StringIO()):
            exec(body, namespace, namespace)


def _surface_frame(n: int = 80, seed: int = 2026) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = np.linspace(-2, 2, n)
    z = rng.uniform(-1, 1, n)
    y = 10 - (x - 0.4) ** 2 - 0.5 * (z + 0.2) ** 2 + rng.normal(0, 0.05, n)
    return pd.DataFrame({"y": y, "x": x, "z": z})


def figs_ws3(out: Path) -> dict:
    """Figures for chapters 106-111, from the same calls those chapters run."""
    out.mkdir(parents=True, exist_ok=True)
    paths = {}
    backup = dict(plt.rcParams)
    apply_plot_theme()

    data = _surface_frame()
    base = {"x": 0.0, "z": 0.0}
    dv = {"x": (-2.0, 2.0), "z": (-1.0, 1.0)}
    specs = {
        "linear": linear_reg(),
        "gam": gen_additive_mod(adjust_deg_free=8),
    }
    methods = ["auto", "slsqp", "trust_constr", "optuna", "cma"]
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    width = 0.35
    for i, (name, spec) in enumerate(specs.items()):
        fit = workflow().add_formula("y ~ x + z").add_model(spec).fit(data)
        counts = []
        for method in methods:
            result = optimize_inputs(fit, base, dv, method=method, seed=2026, max_evals=40)
            counts.append(result.n_evals)
        pos = np.arange(len(methods)) + (i - 0.5) * width
        ax.bar(pos, counts, width, label=name)
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylabel("Logged evaluations")
    ax.set_title("slsqp is the short bar that still reaches the GAM peak")
    ax.legend()
    paths["ch106_eval_counts"] = save(fig, out, "ch106_eval_counts")

    x = np.linspace(0.0, 10.0, 40)
    z = np.sin(np.arange(40.0))
    frame = pd.DataFrame({"y": 2.0 * x + z, "x": x, "z": z})
    fit = workflow().add_formula("y ~ x + z").add_model(linear_reg()).fit(frame)
    future = pd.DataFrame({"x": [1.0, 2.0, 3.0], "z": [0.1, 0.2, 0.3]})
    path = optimize_path(fit, future, {"x": (0.0, 10.0)}, seed=1)
    table = path.path_table()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(table[".step"], table[".pred"], marker="o", label="recommended path")
    base_pred = fit.predict(future)[".pred"].to_numpy()
    ax.plot(table[".step"], base_pred, marker="o", label="baseline path")
    ax.set_xlabel("Step")
    ax.set_ylabel("Predicted y")
    ax.set_title("path_table stores the predictions the search scored")
    ax.legend()
    paths["ch108_horizon_path"] = save(fig, out, "ch108_horizon_path")

    # Chapter 107: same generator as that chapter (no extra z-squared term).
    rng = np.random.default_rng(2026)
    x60 = np.linspace(-2, 2, 60)
    z60 = rng.uniform(-1, 1, 60)
    curve = pd.DataFrame({"y": 10 - (x60 - 0.4) ** 2 + 0.3 * z60, "x": x60, "z": z60})
    xs = np.linspace(-2, 2, 81)
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6), sharey=True)
    panels = [
        ("linear", linear_reg()),
        ("tree", decision_tree(tree_depth=3, min_n=5)),
        ("gam", gen_additive_mod(adjust_deg_free=8)),
    ]
    for ax, (label, spec) in zip(axes, panels):
        fitted = workflow().add_formula("y ~ x + z").add_model(spec).fit(curve)
        grid = pd.DataFrame({"x": xs, "z": 0.0})
        pred = fitted.predict(grid)[".pred"].to_numpy()
        result = optimize_inputs(
            fitted, {"x": 0.0, "z": 0.0}, {"x": (-2.0, 2.0)}, method="auto", seed=2026, max_evals=40
        )
        ax.plot(xs, pred)
        star = pd.DataFrame([{"x": result.best_inputs["x"], "z": 0.0}])
        ax.scatter(
            [result.best_inputs["x"]],
            fitted.predict(star)[".pred"],
            s=90,
            marker="*",
            zorder=5,
            color="#ef5350",
        )
        ax.set_title(f"{label}: {result.method.split('+')[0]}")
        ax.set_xlabel("x")
    axes[0].set_ylabel("Predicted y")
    paths["ch107_three_surfaces"] = save(fig, out, "ch107_three_surfaces")
    plt.rcParams.update(backup)

    diagrams = {
        "ch106_when_to_use": callout_stack(
            [
                (
                    "Line",
                    BG_BLUE,
                    ACCENT_BLUE,
                    "Straight linear_reg. auto reports linprog or milp.",
                ),
                ("Smooth", BG_MINT, ACCENT_GREEN, "A GAM or a polynomial. Name slsqp."),
                ("Tree", BG_AMBER, ACCENT_ORANGE, "An eligible tree. auto reports tree_milp."),
                ("Path", BG_LAVENDER, ACCENT_PURPLE, "A horizon or a category. Stay with auto."),
            ],
            title="Pick the solver from the fit",
        ),
        "ch109_fit_routes": flow_diagram(
            [
                {"label": "desire", "sub": "composite", "color": "lavender"},
                {"label": "shared", "sub": "one budget", "color": "amber"},
                {"label": "new_data", "sub": "a path", "color": "blue"},
                {"label": "else", "sub": "one row", "color": "mint"},
            ],
            title="fit() picks one entry point",
            reject={"label": "clash", "sub": "desire + shared"},
            footnote="The first matching rule wins",
        ),
        "ch110_mcp_tools": flow_diagram(
            [
                {"label": "fit", "sub": "build_and_fit", "color": "blue"},
                {"label": "model id", "sub": "registered fit", "color": "amber"},
                {"label": "search", "sub": "optimize_inputs", "color": "mint"},
            ],
            title="The MCP tool searches a registered fit",
            footnote="horizon > 1 or new_data calls optimize_path",
        ),
        "ch111_four_entries": flow_diagram(
            [
                {"label": "one row", "sub": "optimize_inputs", "color": "blue"},
                {"label": "horizon", "sub": "optimize_path", "color": "amber"},
                {"label": "several fits", "sub": "optimize_desirability", "color": "lavender"},
                {"label": "one budget", "sub": "optimize_shared", "color": "mint"},
            ],
            title="Four entry points",
            footnote="opt_spec().fit() chooses from what the spec stores",
        ),
    }
    for stem, fig in diagrams.items():
        written = save_ddods(fig, stem, out, formats=("png",))
        paths[stem] = written[0]
    return paths


# --------------------------------------------------------------------------
def build(out_dir: Path | None = None) -> dict:
    out = Path(out_dir) if out_dir else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    S = build_scenario()
    written: dict = {}
    written.update(figs_ch50(S, out))
    written.update(figs_ch56(S, out))
    written.update(figs_ch57(S, out))
    p, _ = figs_ch58(S, out)
    written.update(p)
    written.update(figs_ch59(S, out))
    written.update(figs_ch60(S, out))
    p, _ = figs_ch61(S, out)
    written.update(p)
    written.update(figs_ch62(S, out))
    written.update(figs_ws3(out))
    return written


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    for name, path in build(target).items():
        print(name, "->", path)
