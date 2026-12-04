# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate Wave C teaching figures for the Streamlit textbook.

Original diagrams only — no fake social-post screenshots.
Style matches existing mermaid exports: white canvas, rounded cards,
blue / green / orange / purple / red fills.
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from textbook.ddods_styling_guide.graphics import ayu_dark  # noqa: E402

ayu_dark.apply()  # DDODS ayu night-owl theme (book-wide since 2026-12-03)
from matplotlib.patches import FancyBboxPatch

OUT = os.path.join(os.path.dirname(__file__), "..", "textbook", "images")
os.makedirs(OUT, exist_ok=True)

# Palette aligned with existing chapter mermaid figures + Streamlit emerald
BLUE = "#1976D2"
BLUE_BG = "#E3F2FD"
GREEN = "#2E7D32"
GREEN_BG = "#E8F5E9"
ORANGE = "#EF6C00"
ORANGE_BG = "#FFF3E0"
PURPLE = "#6A1B9A"
PURPLE_BG = "#F3E5F5"
RED = "#C62828"
RED_BG = "#FFEBEE"
TEAL = "#047857"
TEAL_BG = "#D1FAE5"
SLATE = "#334155"
GRAY = "#F1F5F9"
INK = "#0F172A"
MUTED = "#475569"


def _save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", path)


def _card(ax, x, y, w, h, facecolor, edgecolor, title, subtitle=None, title_size=10, sub_size=8):
    radius = min(w, h) * 0.18
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.008,rounding_size=%.4f" % radius,
        linewidth=1.4,
        facecolor=facecolor,
        edgecolor=edgecolor,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.62,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
            wrap=True,
        )
        ax.text(
            x + w / 2,
            y + h * 0.28,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color=MUTED,
        )
    else:
        ax.text(
            x + w / 2,
            y + h / 2,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
        )
    return box


def _arrow(ax, x1, y1, x2, y2, color=SLATE):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4, mutation_scale=12),
    )


def _title(ax, text, y=0.96):
    ax.text(0.5, y, text, ha="center", va="center", fontsize=15, fontweight="bold", color=INK, transform=ax.transAxes)


def _new(w=12.5, h=5.4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def pipeline_carousel():
    fig, ax = _new(13.6, 4.8)
    _title(ax, "The modeling story as a 7-beat teaching sequence")
    ax.text(
        0.5,
        0.88,
        "One idea per slide  ·  Recipe → Workflow → Tune → Forecast",
        ha="center",
        va="center",
        fontsize=9.5,
        color=MUTED,
        transform=ax.transAxes,
    )
    slides = [
        ("01 Hook", "The series leaks", BLUE_BG, BLUE),
        ("02 Problem", "Prep on train only", BLUE_BG, BLUE),
        ("03 Shift", "Bind a Workflow", GREEN_BG, GREEN),
        ("04 System", "Recipe + model", GREEN_BG, GREEN),
        ("05 Tune", "Resample, don't peek", ORANGE_BG, ORANGE),
        ("06 Forecast", "h-step + intervals", PURPLE_BG, PURPLE),
        ("07 Proof", "yardstick metrics", TEAL_BG, TEAL),
    ]
    n = len(slides)
    gap = 0.012
    left = 0.03
    width = (0.94 - gap * (n - 1)) / n
    y, h = 0.18, 0.56
    for i, (title, sub, bg, edge) in enumerate(slides):
        x = left + i * (width + gap)
        _card(ax, x, y, width, h, bg, edge, title, sub, title_size=10.5, sub_size=8)
        if i < n - 1:
            _arrow(ax, x + width + 0.002, y + h / 2, x + width + gap - 0.002, y + h / 2)
    ax.text(
        0.5,
        0.08,
        "Layout inspired by vault carousel outline (hook → system → proof), rewritten for tidymodels teaching.",
        ha="center",
        va="center",
        fontsize=8,
        color=MUTED,
        style="italic",
        transform=ax.transAxes,
    )
    _save(fig, "visual_pipeline_carousel.png")


def prep_bake():
    fig, ax = _new(12.2, 4.6)
    _title(ax, "Recipe prep / bake: fit once on train, apply everywhere")
    _card(ax, 0.04, 0.28, 0.22, 0.42, GRAY, SLATE, "Recipe spec", "lazy step list", 11, 8.5)
    _card(ax, 0.34, 0.28, 0.28, 0.42, BLUE_BG, BLUE, "prep(train)", "learn means, levels, lags", 12, 8.5)
    _card(ax, 0.70, 0.52, 0.26, 0.28, GREEN_BG, GREEN, "bake(train)", "in-sample features", 11, 8)
    _card(ax, 0.70, 0.16, 0.26, 0.28, ORANGE_BG, ORANGE, "bake(test)", "same parameters", 11, 8)
    _arrow(ax, 0.26, 0.49, 0.34, 0.49)
    _arrow(ax, 0.62, 0.55, 0.70, 0.64)
    _arrow(ax, 0.62, 0.43, 0.70, 0.30)
    ax.text(0.48, 0.12, "Never prep on the holdout. That is the leakage the recipe contract exists to prevent.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch08_prep_bake_cycle.png")


def stacking_flow():
    fig, ax = _new(12.4, 5.0)
    _title(ax, "Stacking: diverse out-of-fold predictions, then a meta-learner")
    _card(ax, 0.04, 0.38, 0.18, 0.36, GRAY, SLATE, "Training data", "V-fold / TSCV", 10.5, 8)
    _card(ax, 0.30, 0.64, 0.20, 0.20, BLUE_BG, BLUE, "linear_reg", "OOF preds", 10, 8)
    _card(ax, 0.30, 0.38, 0.20, 0.20, GREEN_BG, GREEN, "rand_forest", "OOF preds", 10, 8)
    _card(ax, 0.30, 0.12, 0.20, 0.20, ORANGE_BG, ORANGE, "boost_tree", "OOF preds", 10, 8)
    _card(ax, 0.58, 0.34, 0.16, 0.34, PURPLE_BG, PURPLE, "Stacked\nmatrix", "N × 3", 11, 8)
    _card(ax, 0.80, 0.34, 0.16, 0.34, TEAL_BG, TEAL, "Elastic net", "blend weights", 11, 8)
    _arrow(ax, 0.22, 0.56, 0.30, 0.74)
    _arrow(ax, 0.22, 0.56, 0.30, 0.48)
    _arrow(ax, 0.22, 0.56, 0.30, 0.22)
    _arrow(ax, 0.50, 0.74, 0.58, 0.56)
    _arrow(ax, 0.50, 0.48, 0.58, 0.51)
    _arrow(ax, 0.50, 0.22, 0.58, 0.46)
    _arrow(ax, 0.74, 0.51, 0.80, 0.51)
    _save(fig, "ch20_stacking_flow.png")


def reconciliation_methods():
    fig, ax = _new(12.4, 5.2)
    _title(ax, "Four reconciliation methods, one coherence constraint")
    ax.text(0.5, 0.88, "Children must sum to parents after reconcile()", ha="center", fontsize=9.5, color=MUTED, transform=ax.transAxes)
    cards = [
        ("BottomUp", "Sum leaf forecasts", "Simple, coherent by construction", BLUE_BG, BLUE),
        ("TopDown", "Disaggregate the top", "Needs historical proportions", GREEN_BG, GREEN),
        ("MinTrace", "OLS / WLS projection", "Closest coherent set", ORANGE_BG, ORANGE),
        ("OptimalCombination", "Alias of MinTrace OLS", "Same math, shorter name", PURPLE_BG, PURPLE),
    ]
    for i, (title, line1, line2, bg, edge) in enumerate(cards):
        x = 0.04 + i * 0.24
        _card(ax, x, 0.28, 0.22, 0.48, bg, edge, title, line1 + "\n" + line2, 11.5, 8)
    ax.text(0.5, 0.14, "HierarchySpec.from_groups(data, levels=[...])  —  parameter is levels=, not group_col=",
            ha="center", fontsize=8.5, color=MUTED, family="monospace", transform=ax.transAxes)
    _save(fig, "ch23_reconciliation_methods.png")


def production_lifecycle():
    fig, ax = _new(12.6, 4.8)
    _title(ax, "Prototype to production: the same API, extra knobs")
    steps = [
        ("n_jobs", "parallel loky", BLUE_BG, BLUE),
        ("drop_na_target", "NaN-aware splits", GREEN_BG, GREEN),
        ("formula / recipe grids", "systematic search", ORANGE_BG, ORANGE),
        ("conformal_predict", "intervals at scale", PURPLE_BG, PURPLE),
        ("Blueprint", "immutable serialize", TEAL_BG, TEAL),
    ]
    n = len(steps)
    width = 0.16
    gap = 0.03
    left = 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.28, width, 0.44, bg, edge, title, sub, 10.5, 8)
        if i < n - 1:
            _arrow(ax, x + width, 0.50, x + width + gap, 0.50)
    ax.text(0.5, 0.14, "Large nested fits cap workers automatically (OOM guard). Pass an explicit small n_jobs to silence the warning.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch32_production_lifecycle.png")


def sensitivity_methods():
    fig, ax = _new(12.4, 6.0)
    _title(ax, "Nine sensitivity methods, one dispatcher")
    ax.text(0.5, 0.90, "fit.sensitivity(data, method=...)   or   sensitivity(fit, data, method=...)",
            ha="center", fontsize=9, color=MUTED, family="monospace", transform=ax.transAxes)
    methods = [
        ("pfi", "Shuffle a column.\nMetric drop = importance.", BLUE_BG, BLUE),
        ("pdp", "Average prediction\nacross a feature grid.", GREEN_BG, GREEN),
        ("ice", "One curve per row.\nHeterogeneous effects.", ORANGE_BG, ORANGE),
        ("ale", "Local accumulated\neffects; less bias.", PURPLE_BG, PURPLE),
        ("oat", "One-at-a-time\nperturbations.", TEAL_BG, TEAL),
        ("tornado", "Ranked swing chart\nfor stakeholders.", RED_BG, RED),
        ("elasticity", "Percent response to\na 1% feature move.", BLUE_BG, BLUE),
        ("scenario", "Named what-if\ninput shocks.", GREEN_BG, GREEN),
        ("morris", "Screening design\n(SALib extra).", ORANGE_BG, ORANGE),
    ]
    for i, (title, sub, bg, edge) in enumerate(methods):
        r, c = divmod(i, 3)
        x = 0.06 + c * 0.31
        y = 0.58 - r * 0.26
        _card(ax, x, y, 0.28, 0.22, bg, edge, title, sub, 12, 8)
    _save(fig, "ch34_sensitivity_methods.png")


def recipe_categories():
    fig, ax = _new(12.6, 6.2)
    _title(ax, "166 recipe steps in twelve real categories")
    cats = [
        ("Imputation", "mean / KNN / MICE / LOCF"),
        ("Normalization", "center, scale, normalize"),
        ("Encoding", "dummy, other, novel"),
        ("Feature eng.", "lag, interact, poly"),
        ("Discretization", "cut, discretize"),
        ("Filtering", "corr, nzv, lincomb"),
        ("Supervised filter", "pvalue, vip"),
        ("Feature selection", "VIF, Boruta, knockoff"),
        ("Ensemble select", "for_model, genetic"),
        ("Time series", "lag, rolling, Fourier"),
        ("Financial", "RSI, ATR, regime"),
        ("Row operations", "naomit, slice, arrange"),
    ]
    colors = [
        (BLUE_BG, BLUE), (GREEN_BG, GREEN), (ORANGE_BG, ORANGE), (PURPLE_BG, PURPLE),
        (TEAL_BG, TEAL), (RED_BG, RED), (BLUE_BG, BLUE), (GREEN_BG, GREEN),
        (ORANGE_BG, ORANGE), (PURPLE_BG, PURPLE), (TEAL_BG, TEAL), (RED_BG, RED),
    ]
    for i, ((title, sub), (bg, edge)) in enumerate(zip(cats, colors)):
        r, c = divmod(i, 4)
        x = 0.04 + c * 0.24
        y = 0.60 - r * 0.26
        _card(ax, x, y, 0.22, 0.22, bg, edge, title, sub, 10.5, 8)
    ax.text(0.5, 0.06, "Default selectors exclude the outcome. Univariate series fall back to all_numeric() automatically.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch35_recipe_categories.png")


def model_categories():
    fig, ax = _new(12.8, 6.4)
    _title(ax, "57 model specs · 67 engines · one ModelSpec contract")
    groups = [
        ("Baseline", "null_model, naive_reg", GRAY, SLATE),
        ("Linear / GLM", "linear_reg, glm, GAM", BLUE_BG, BLUE),
        ("Robust / quantile", "huber, quantile, ridge", GREEN_BG, GREEN),
        ("Trees & boosting", "tree, RF, XGB, LGB", ORANGE_BG, ORANGE),
        ("SVM / other", "svm_*, knn, mlp, mars", PURPLE_BG, PURPLE),
        ("Time series", "ARIMA, Prophet, ETS", TEAL_BG, TEAL),
        ("Hybrid TS", "arima_boost, lm_gam", RED_BG, RED),
        ("Panel / recursive", "panel_reg, window_reg", BLUE_BG, BLUE),
        ("Bayesian", "pymc, dynamic_reg", PURPLE_BG, PURPLE),
        ("Causal / special", "causal_forest, rule_fit", GREEN_BG, GREEN),
    ]
    for i, (title, sub, bg, edge) in enumerate(groups):
        r, c = divmod(i, 5)
        x = 0.03 + c * 0.194
        y = 0.52 - r * 0.34
        _card(ax, x, y, 0.18, 0.28, bg, edge, title, sub, 10, 8)
    ax.text(0.5, 0.08, "sarimax_reg is deprecated — use arima_reg. Dual-path: standard mold/forge vs raw-path fit_raw.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch36_model_categories.png")


def eight_layer_stack():
    fig, ax = _new(12.6, 6.6)
    _title(ax, "Dependency direction is upward: Layer N may import 1..N-1")
    layers = [
        ("8  py_workflowsets", "multi-model comparison", PURPLE_BG, PURPLE),
        ("7  py_tune", "grid / Bayes / race / GA", ORANGE_BG, ORANGE),
        ("6  py_yardstick", "metrics + interval scores", GREEN_BG, GREEN),
        ("5  py_recipes", "166 feature steps", BLUE_BG, BLUE),
        ("4  py_workflows", "formula / recipe + model", TEAL_BG, TEAL),
        ("3  py_rsample", "splits and CV", ORANGE_BG, ORANGE),
        ("2  py_parsnip", "ModelSpec / engines", GREEN_BG, GREEN),
        ("1  py_hardhat", "mold / forge / Blueprint", BLUE_BG, BLUE),
        ("0  py_core", "immutable + pickle-safe", GRAY, SLATE),
    ]
    for i, (title, sub, bg, edge) in enumerate(layers):
        y = 0.82 - i * 0.084
        _card(ax, 0.08, y, 0.50, 0.068, bg, edge, title, None, 10, 8)
        ax.text(0.62, y + 0.034, sub, ha="left", va="center", fontsize=9.5, color=MUTED)
    ax.text(0.5, 0.05, "Advanced packages (bayes, interpret, backtest, mlflow, visualize, stacks, story, reconcile, causal, sensitivity, mcp) sit beside the core stack.",
            ha="center", fontsize=8, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch37_eight_layer_stack.png")


def residual_boosting():
    fig, ax = _new(12.6, 5.0)
    _title(ax, "Residual boosting and two ways to rank a WorkflowSet")
    _card(ax, 0.03, 0.30, 0.20, 0.42, BLUE_BG, BLUE, "Nested fit", "one model / group", 11, 8)
    _card(ax, 0.27, 0.30, 0.20, 0.42, ORANGE_BG, ORANGE, "Residuals", "get_group_residuals()", 10.5, 8)
    _card(ax, 0.51, 0.30, 0.20, 0.42, GREEN_BG, GREEN, "Stage-2", "fit_residuals()", 11, 8)
    _card(ax, 0.75, 0.52, 0.22, 0.22, PURPLE_BG, PURPLE, "desirability()", "absolute targets", 10, 8)
    _card(ax, 0.75, 0.26, 0.22, 0.22, TEAL_BG, TEAL, "pareto()", "non-dominated front", 10, 8)
    _arrow(ax, 0.23, 0.51, 0.27, 0.51)
    _arrow(ax, 0.47, 0.51, 0.51, 0.51)
    _arrow(ax, 0.71, 0.58, 0.75, 0.62)
    _arrow(ax, 0.71, 0.42, 0.75, 0.36)
    ax.text(0.5, 0.12, "Undersized groups are skipped (min_group_size=30). allow_pooled_fallback=True restores the leaky pooled recipe.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch38_residual_boosting.png")


def panel_guards():
    fig, ax = _new(12.6, 5.2)
    _title(ax, "Panel-safe steps and interval metrics")
    _card(ax, 0.04, 0.48, 0.28, 0.32, BLUE_BG, BLUE, "step_hampel", "trailing MAD despike", 11, 8.5)
    _card(ax, 0.36, 0.48, 0.28, 0.32, GREEN_BG, GREEN, "step_cumcount_sign", "causal same-sign streak", 11, 8.5)
    _card(ax, 0.68, 0.48, 0.28, 0.32, ORANGE_BG, ORANGE, "step_impute_locf", "forward fill only", 11, 8.5)
    _card(ax, 0.04, 0.12, 0.28, 0.26, PURPLE_BG, PURPLE, "interval_coverage", "did the band hit?", 10.5, 8)
    _card(ax, 0.36, 0.12, 0.28, 0.26, TEAL_BG, TEAL, "interval_width", "how wide is it?", 10.5, 8)
    _card(ax, 0.68, 0.12, 0.28, 0.26, RED_BG, RED, "winkler_score", "width + miss penalty", 10.5, 8)
    ax.text(0.5, 0.42, "Pass group_by= on stacked panels. center=True / direction='backward' leak the future.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch39_panel_guards.png")


def special_ts():
    fig, ax = _new(12.8, 5.4)
    _title(ax, "When to reach for the special TS / sparse specs")
    specs = [
        ("window_reg", "Rolling mean baseline.\nFlat path over the horizon.", BLUE_BG, BLUE),
        ("croston_reg", "Intermittent demand.\nMany zeros.", GREEN_BG, GREEN),
        ("tbats_reg", "Multiple seasonalities.\nCostly on short monthly.", ORANGE_BG, ORANGE),
        ("varmax_reg", "Several outcomes together.\ny1 + y2 ~ date", PURPLE_BG, PURPLE),
        ("rule_fit", "Rules + linear terms.\n.set_mode('regression')", TEAL_BG, TEAL),
    ]
    for i, (title, sub, bg, edge) in enumerate(specs):
        x = 0.03 + i * 0.194
        _card(ax, x, 0.22, 0.18, 0.52, bg, edge, title, sub, 11, 8)
    ax.text(0.5, 0.10, "statsforecast and imodels are core pins. Still wrap fits in try/except on a stripped install.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch40_special_ts_models.png")


def dlm_and_update():
    fig, ax = _new(12.8, 5.6)
    _title(ax, "Walking coefficients vs sequential posterior update")
    _card(ax, 0.04, 0.42, 0.28, 0.38, BLUE_BG, BLUE, "linear_reg", "one β for the whole window", 12, 8.5)
    _card(ax, 0.36, 0.42, 0.28, 0.38, PURPLE_BG, PURPLE, "dynamic_reg", "β_t random-walks (DLM)", 12, 8.5)
    _card(ax, 0.68, 0.42, 0.28, 0.38, TEAL_BG, TEAL, "ModelFit.update()", "moment-match + new MCMC", 11.5, 8.5)
    ax.text(0.18, 0.30, "extract_outputs() coefficients\nare the usual fixed snapshot", ha="center", fontsize=8, color=MUTED)
    ax.text(0.50, 0.30, "coef_trace = full trajectory;\ncoefficients table = LAST t", ha="center", fontsize=8, color=MUTED)
    ax.text(0.82, 0.30, "4 PyMC engines only.\ndynamic_reg.update() is a hole", ha="center", fontsize=8, color=MUTED)
    ax.text(0.5, 0.12, "Forecast beyond the DLM window holds the last state; interval width still grows with random-walk variance.",
            ha="center", fontsize=8.5, color=MUTED, transform=ax.transAxes)
    _save(fig, "ch41_dlm_walk_and_update.png")


def visual_hierarchy_cards():
    """Carousel-style card stack used on the Visual Atlas page."""
    fig, ax = _new(12.4, 4.6)
    _title(ax, "Visual hierarchy used in this wave")
    rules = [
        ("One idea", "Each figure answers\none teaching question", BLUE_BG, BLUE),
        ("Left → right", "Time and pipeline\nread as a sequence", GREEN_BG, GREEN),
        ("Color = role", "Blue spec, green fit,\norange evaluate", ORANGE_BG, ORANGE),
        ("Caption first", "Alt text is the lesson,\nnot decoration", PURPLE_BG, PURPLE),
    ]
    for i, (title, sub, bg, edge) in enumerate(rules):
        x = 0.05 + i * 0.235
        _card(ax, x, 0.22, 0.21, 0.52, bg, edge, title, sub, 13, 8.5)
    _save(fig, "visual_hierarchy_rules.png")


def main():
    pipeline_carousel()
    prep_bake()
    stacking_flow()
    reconciliation_methods()
    production_lifecycle()
    sensitivity_methods()
    recipe_categories()
    model_categories()
    eight_layer_stack()
    residual_boosting()
    panel_guards()
    special_ts()
    dlm_and_update()
    visual_hierarchy_cards()
    print("done")


if __name__ == "__main__":
    main()
