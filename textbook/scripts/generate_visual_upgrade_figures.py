# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate visual-upgrade teaching figures for the Streamlit / MkDocs textbook.

Original diagrams and teaching plots only — no fake product UI screenshots.
Palette and card helpers match Wave C (emerald / Material teal).
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Reuse Wave C helpers / palette when available.
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from generate_wave_c_figures import (  # noqa: E402
    BLUE,
    BLUE_BG,
    GREEN,
    GREEN_BG,
    GRAY,
    INK,
    MUTED,
    ORANGE,
    ORANGE_BG,
    OUT,
    PURPLE,
    PURPLE_BG,
    RED,
    RED_BG,
    SLATE,
    TEAL,
    TEAL_BG,
    _arrow,
    _card,
    _new,
    _save,
    _title,
)


def _note(ax, text, y=0.08):
    ax.text(
        0.5,
        y,
        text,
        ha="center",
        va="center",
        fontsize=8.5,
        color=MUTED,
        transform=ax.transAxes,
    )


def pit_of_success():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "Pit of success: the easy path is the leak-safe path")
    _card(
        ax,
        0.04,
        0.22,
        0.42,
        0.58,
        RED_BG,
        RED,
        "Easy to leak (raw sklearn)",
        "scale on all rows  →  then split\nfit_transform(train+test)",
        11.5,
        8.5,
    )
    _card(
        ax,
        0.54,
        0.22,
        0.42,
        0.58,
        GREEN_BG,
        GREEN,
        "Hard to leak (Workflow)",
        "split first  →  Recipe.prep(train)\nbake(test) with the same Blueprint",
        11.5,
        8.5,
    )
    _arrow(ax, 0.46, 0.51, 0.54, 0.51, color=TEAL)
    _note(ax, "mold/forge + Workflow.fit() bind preprocessing to training rows. You do not have to remember transform vs fit_transform.")
    _save(fig, "ch01_pit_of_success.png")


def modelspec_contract():
    fig, ax = _new(12.6, 4.8)
    _title(ax, "ModelSpec is a frozen description — fit() is a new object")
    steps = [
        ("linear_reg()", "immutable spec", BLUE_BG, BLUE),
        (".set_engine()", "sklearn / statsmodels / pymc", GREEN_BG, GREEN),
        (".set_mode()", "regression / classification", ORANGE_BG, ORANGE),
        (".fit(data, formula)", "returns ModelFit", TEAL_BG, TEAL),
    ]
    n = len(steps)
    width, gap, left = 0.20, 0.04, 0.04
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 11, 8)
        if i < n - 1:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "Never mutate a spec in place. Swap the spec on a Workflow; the recipe and split stay put.")
    _save(fig, "ch06_modelspec_contract.png")


def metric_set_bundle():
    fig, ax = _new(12.6, 5.2)
    _title(ax, "metric_set() is one callable — columns are metric and value")
    _card(ax, 0.04, 0.38, 0.18, 0.36, GRAY, SLATE, "actuals", "y", 11, 8)
    _card(ax, 0.04, 0.12, 0.18, 0.20, GRAY, SLATE, "predictions", ".pred", 10.5, 8)
    _card(ax, 0.30, 0.22, 0.22, 0.46, BLUE_BG, BLUE, "metric_set(...)", "rmse, mae, mape, r_squared", 11, 8)
    metrics = [("rmse", ORANGE_BG, ORANGE), ("mae", GREEN_BG, GREEN), ("mape", PURPLE_BG, PURPLE), ("r_squared", TEAL_BG, TEAL)]
    for i, (name, bg, edge) in enumerate(metrics):
        y = 0.58 - i * 0.13
        _card(ax, 0.60, y, 0.16, 0.11, bg, edge, name, None, 10, 8)
        _card(ax, 0.78, y, 0.16, 0.11, GRAY, SLATE, "value", None, 10, 8)
    _arrow(ax, 0.22, 0.56, 0.30, 0.50)
    _arrow(ax, 0.22, 0.22, 0.30, 0.40)
    _arrow(ax, 0.52, 0.45, 0.60, 0.45)
    _note(ax, "Not .metric / .estimate. Interval helpers take Series: coverage(truth, lower, upper), not a prediction DataFrame.")
    _save(fig, "ch09_metric_set.png")


def tune_placeholder_flow():
    fig, ax = _new(12.6, 4.8)
    _title(ax, "tune() is a hole in the spec — the grid fills it later")
    steps = [
        ("spec(penalty=tune())", "placeholder", BLUE_BG, BLUE),
        ("param_info / grid", "range + trans", GREEN_BG, GREEN),
        ("tune_grid / random", "resample, don't peek", ORANGE_BG, ORANGE),
        ("select_best()", "then finalize()", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.21, 0.035, 0.04
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 10.5, 8)
        if i < 3:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "fit_resamples() on an untuned workflow is the baseline. Tuning without a holdout-safe resample is just overfitting with extra steps.")
    _save(fig, "ch12_tune_placeholder.png")


def grid_regular_vs_random():
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0))
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(3)
    levels = np.array([0.001, 0.0056, 0.032, 0.18, 1.0])
    mix = np.linspace(0.0, 1.0, 5)
    xx, yy = np.meshgrid(np.log10(levels), mix)
    axes[0].scatter(xx, yy, s=70, c=BLUE, edgecolors=INK, linewidths=0.4, zorder=3)
    axes[0].set_title("grid_regular — 5 × 5 lattice", fontweight="bold", color=INK)
    rx = rng.uniform(-3.0, 0.0, 25)
    ry = rng.uniform(0.0, 1.0, 25)
    axes[1].scatter(rx, ry, s=70, c=ORANGE, edgecolors=INK, linewidths=0.4, zorder=3)
    axes[1].set_title("grid_random — 25 draws", fontweight="bold", color=INK)
    for ax in axes:
        ax.set_xlabel("log10(penalty)")
        ax.set_ylabel("mixture")
        ax.set_xlim(-3.15, 0.15)
        ax.set_ylim(-0.08, 1.08)
        ax.set_facecolor("white")
        ax.grid(True, alpha=0.25)
        for spine in ax.spines.values():
            spine.set_color(SLATE)
    fig.suptitle("Same budget, different coverage of the (penalty, mixture) plane", fontsize=14, fontweight="bold", color=INK, y=0.98)
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.text(0.5, 0.02, "Use grid_regular when you want every corner. Use grid_random (or tune_random) when the space is wider than you can afford to enumerate.", ha="center", fontsize=8.5, color=MUTED)
    _save(fig, "ch13_grid_regular_vs_random.png")


def workflowset_cross():
    fig, ax = _new(12.6, 5.4)
    _title(ax, "WorkflowSet.from_cross: every preprocessor × every model")
    formulas = ["y ~ price", "y ~ price + promo", "recipe A"]
    models = ["linear_reg", "rand_forest", "boost_tree"]
    for i, name in enumerate(formulas):
        _card(ax, 0.04, 0.62 - i * 0.18, 0.22, 0.15, BLUE_BG, BLUE, name, None, 10, 8)
    for j, name in enumerate(models):
        _card(ax, 0.74, 0.62 - j * 0.18, 0.22, 0.15, GREEN_BG, GREEN, name, None, 10, 8)
    k = 0
    for i in range(3):
        for j in range(3):
            r, c = divmod(k, 3)
            x = 0.32 + c * 0.13
            y = 0.62 - r * 0.18
            _card(ax, x, y, 0.12, 0.15, ORANGE_BG, ORANGE, f"{i+1}×{j+1}", None, 9, 8)
            k += 1
    ax.text(0.15, 0.86, "preprocessors", ha="center", fontsize=9, color=MUTED, transform=ax.transAxes)
    ax.text(0.85, 0.86, "models", ha="center", fontsize=9, color=MUTED, transform=ax.transAxes)
    ax.text(0.51, 0.86, "9 workflows, one resample", ha="center", fontsize=9, color=MUTED, transform=ax.transAxes)
    _note(ax, "Then collect_metrics() / rank_results(). generate_formula_combinations() feeds the left column; generate_recipe_grid() feeds recipe variants.")
    _save(fig, "ch15_workflowset_cross.png")


def encoding_methods():
    fig, ax = _new(12.8, 5.2)
    _title(ax, "Four encoding steps — pick by cardinality and unseen levels")
    cards = [
        ("step_dummy", "One-hot; drops a reference\nunless one_hot=True", BLUE_BG, BLUE),
        ("step_other", "Collapse rare levels\nto 'other'", GREEN_BG, GREEN),
        ("step_novel", "Unseen-at-predict\nlevel bucket", ORANGE_BG, ORANGE),
        ("step_integer", "Ordinal codes\nfor ordered factors", PURPLE_BG, PURPLE),
    ]
    for i, (title, sub, bg, edge) in enumerate(cards):
        _card(ax, 0.04 + i * 0.24, 0.26, 0.22, 0.50, bg, edge, title, sub, 12, 8.5)
    _note(ax, "Trees tolerate one_hot=True. Linear models want a reference level. Always pair dummy with other/novel when the test set can invent a neighborhood.")
    _save(fig, "ch17_encoding_methods.png")


def conformal_methods():
    fig, ax = _new(12.8, 5.4)
    _title(ax, "Five conformal methods — coverage is the contract, width is the cost")
    cards = [
        ("split", "Hold out a calibration\nset. Fast. Needs n > 1/α.", BLUE_BG, BLUE),
        ("cv+", "Out-of-fold scores.\nBetter on short series.", GREEN_BG, GREEN),
        ("jackknife+", "Leave-one-out.\nExpensive, tight theory.", ORANGE_BG, ORANGE),
        ("enbpi", "TS / residual bootstrap.\nSerial dependence.", PURPLE_BG, PURPLE),
        ("auto", "Picks a method from\nthe data size.", TEAL_BG, TEAL),
    ]
    for i, (title, sub, bg, edge) in enumerate(cards):
        _card(ax, 0.03 + i * 0.194, 0.24, 0.18, 0.52, bg, edge, title, sub, 12, 8.5)
    _note(ax, "conformal_predict(data, alpha=0.05, method='auto'). Always report interval_coverage next to interval_width.")
    _save(fig, "ch19_conformal_methods.png")


def dual_path():
    fig, ax = _new(12.8, 5.2)
    _title(ax, "Dual path: mold/forge vs fit_raw — the engine chooses")
    _card(ax, 0.04, 0.22, 0.44, 0.56, BLUE_BG, BLUE, "Standard path", "mold → fit(X, y) → forge → predict\nlinear_reg, trees, boost, SVM", 13, 9)
    _card(ax, 0.52, 0.22, 0.44, 0.56, PURPLE_BG, PURPLE, "Raw path (time series)", "fit_raw / predict_raw\narima_reg, prophet_reg, dynamic_reg", 13, 9)
    _note(ax, "Dispatch is hasattr(engine, 'fit_raw'). You do not pick a path on the Workflow. explain() / SHAP is NotImplementedError on raw-path TS — use sensitivity(method='pfi').")
    _save(fig, "ch21_dual_path.png")


def nested_skip():
    fig, ax = _new(12.6, 5.2)
    _title(ax, "Undersized groups: skip is the default, pooled fallback leaks")
    _card(ax, 0.04, 0.28, 0.28, 0.46, GREEN_BG, GREEN, "n ≥ 30", "fit_nested keeps the group\nper_group_prep=True", 12, 8.5)
    _card(ax, 0.36, 0.28, 0.28, 0.46, ORANGE_BG, ORANGE, "n < 30 (default)", "SKIP the group\nallow_pooled_fallback=False", 12, 8.5)
    _card(ax, 0.68, 0.28, 0.28, 0.46, RED_BG, RED, "opt-in leak", "allow_pooled_fallback=True\nuses a pooled global_recipe", 11.5, 8.5)
    _note(ax, "Formula-only workflows never skip: per_group_prep falls back to False without a recipe. Use add_recipe() if you want the guard.")
    _save(fig, "ch24_nested_skip.png")


def mlflow_loop():
    fig, ax = _new(12.6, 4.8)
    _title(ax, "py_mlflow: fit → log → register → monitor")
    steps = [
        ("Workflow.fit", "ModelFit / WorkflowFit", BLUE_BG, BLUE),
        ("save_model", "py_tidymodels flavor", GREEN_BG, GREEN),
        ("Registry", "dev / staging / prod", ORANGE_BG, ORANGE),
        ("ModelCard", "governance snapshot", PURPLE_BG, PURPLE),
        ("monitor", "drift on live preds", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.16, 0.03, 0.05
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.46, bg, edge, title, sub, 11, 8)
        if i < 4:
            _arrow(ax, x + width, 0.49, x + width + gap, 0.49)
    _note(ax, "The flavor serializes Blueprint with the fit. A .pkl of coefficients alone cannot forge() new data.")
    _save(fig, "ch29_mlflow_loop.png")


def pfi_tornado_plot():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.2))
    fig.patch.set_facecolor("white")
    features = ["lag_1", "price", "promo", "temp", "holiday"]
    pfi = np.array([0.34, 0.22, 0.11, 0.07, 0.02])
    lo = np.array([-8.4, -4.1, -2.2, -1.0, -0.3])
    hi = np.array([9.1, 3.6, 1.8, 1.2, 0.4])
    colors = [TEAL, BLUE, GREEN, ORANGE, PURPLE]
    axes[0].barh(features[::-1], pfi[::-1], color=colors[::-1], edgecolor=INK, linewidth=0.5)
    axes[0].set_xlabel("Δ RMSE after shuffle")
    axes[0].set_title("PFI — shuffle a column", fontweight="bold", color=INK)
    y = np.arange(len(features))
    axes[1].hlines(y, lo[::-1], hi[::-1], color=SLATE, lw=2)
    axes[1].plot(lo[::-1], y, "o", color=ORANGE, ms=7)
    axes[1].plot(hi[::-1], y, "o", color=TEAL, ms=7)
    axes[1].axvline(0, color=SLATE, lw=0.8, ls="--")
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(features[::-1])
    axes[1].set_xlabel("prediction swing")
    axes[1].set_title("Tornado — low vs high shock", fontweight="bold", color=INK)
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, axis="x", alpha=0.25)
    fig.suptitle("Two sensitivity readouts of the same fitted workflow", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.text(0.5, 0.02, "fit.sensitivity(data, method='pfi')  ·  method='tornado'. Raw-path TS engines: use these, not explain().", ha="center", fontsize=8.5, color=MUTED)
    _save(fig, "ch34_pfi_tornado.png")


def selector_policy():
    fig, ax = _new(12.8, 5.2)
    _title(ax, "Default selectors exclude the outcome — univariate falls back")
    _card(ax, 0.04, 0.28, 0.28, 0.46, GREEN_BG, GREEN, "Multivariate", "all_numeric_predictors()\nskips the outcome", 12, 8.5)
    _card(ax, 0.36, 0.28, 0.28, 0.46, ORANGE_BG, ORANGE, "Univariate series", "zero predictors → fallback\nto all_numeric()", 12, 8.5)
    _card(ax, 0.68, 0.28, 0.28, 0.46, BLUE_BG, BLUE, "Opt in", "name the column or\npass all_numeric()", 12, 8.5)
    _note(ax, "Value-changing steps (log, sqrt, boxcox, yeojohnson, inverse, stationary) default to a new column. inplace=True / suffix=None is the legacy overwrite.")
    _save(fig, "ch35_selector_policy.png")


def catalog_dual_path():
    fig, ax = _new(12.8, 5.4)
    _title(ax, "Catalog split: tabular specs vs raw-path time series")
    _card(ax, 0.04, 0.22, 0.44, 0.56, BLUE_BG, BLUE, "Standard / mold-forge", "linear_reg, glm, trees, boost,\nSVM, mlp, panel_reg, causal_*", 13, 9)
    _card(ax, 0.52, 0.22, 0.44, 0.56, PURPLE_BG, PURPLE, "Raw-path TS", "arima_reg, prophet_reg, ETS,\nTBATS, dynamic_reg, window_reg", 13, 9)
    _note(ax, "sarimax_reg is deprecated — use arima_reg. rule_fit() ships mode='unknown'; call .set_mode('regression').")
    _save(fig, "ch36_dual_path_catalog.png")


def desirability_ramp():
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.0))
    fig.patch.set_facecolor("white")
    rmse = np.array([0.4, 0.9, 1.4, 2.2])
    labels = ["A", "B", "C", "D"]
    rel = 1.0 - (rmse - rmse.min()) / (rmse.max() - rmse.min())
    axes[0].bar(labels, rel, color=[TEAL, GREEN, ORANGE, RED], edgecolor=INK, linewidth=0.5)
    axes[0].set_ylim(0, 1.15)
    axes[0].set_title("rank_results — relative min-max", fontweight="bold", color=INK)
    axes[0].set_ylabel("scaled score (worst is always 0)")
    low, high = 0.5, 1.2
    d = np.clip((high - rmse) / (high - low), 0, 1)
    axes[1].bar(labels, d, color=[TEAL, GREEN, ORANGE, RED], edgecolor=INK, linewidth=0.5)
    axes[1].axhline(0, color=SLATE, lw=0.6)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("desirability — absolute gate (high=1.2)", fontweight="bold", color=INK)
    axes[1].set_ylabel("d_rmse  (C and D are zeroed)")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(True, axis="y", alpha=0.25)
    fig.suptitle("Relative rank never fails a domain gate. Desirability can.", fontsize=14, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0.06, 1, 0.93))
    fig.text(0.5, 0.02, "desirability() is a weighted geometric mean: any metric at 0 zeroes the composite. pareto() keeps the non-dominated front instead.", ha="center", fontsize=8.5, color=MUTED)
    _save(fig, "ch38_desirability_ramp.png")


def winkler_score_plot():
    fig, ax = plt.subplots(figsize=(12.4, 5.0))
    fig.patch.set_facecolor("white")
    t = np.arange(12)
    y = 10 + 0.4 * t + np.array([0.2, -0.3, 0.1, 1.8, 0.0, -0.2, 0.3, 3.4, 0.1, -0.4, 0.2, 0.0])
    lo = 10 + 0.4 * t - 1.2
    hi = 10 + 0.4 * t + 1.2
    ax.fill_between(t, lo, hi, color=BLUE_BG, alpha=0.9, label="interval")
    ax.plot(t, lo, color=BLUE, lw=1.2)
    ax.plot(t, hi, color=BLUE, lw=1.2)
    ax.plot(t, y, "o-", color=INK, lw=1.6, label="truth")
    miss = np.where((y < lo) | (y > hi))[0]
    ax.scatter(t[miss], y[miss], s=90, facecolors="none", edgecolors=RED, linewidths=2, zorder=5, label="miss (Winkler penalty)")
    ax.set_title("Winkler = width + (2/α) × miss distance", fontweight="bold", color=INK)
    ax.set_xlabel("horizon step")
    ax.set_ylabel("y")
    ax.legend(frameon=False, loc="upper left")
    ax.grid(True, alpha=0.25)
    ax.set_facecolor("white")
    fig.text(0.5, 0.02, "interval_coverage · interval_width · winkler_score(truth, lower, upper, alpha=). Narrow + undercovering loses on Winkler.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "ch39_winkler.png")


def intermittent_demand():
    fig, ax = plt.subplots(figsize=(12.4, 5.0))
    fig.patch.set_facecolor("white")
    rng = np.random.default_rng(2)
    n = 36
    demand = rng.choice([0.0, 0.0, 0.0, 0.0, 4.0, 7.0, 11.0], size=n)
    t = np.arange(n)
    ax.vlines(t, 0, demand, color=SLATE, lw=2)
    ax.plot(t, demand, "o", color=INK, ms=4)
    # Croston-style level: size / interval (teaching schematic, not a library dump)
    occ = np.where(demand > 0)[0]
    level = np.full(n, np.nan)
    if len(occ):
        sizes = demand[occ]
        gaps = np.diff(np.concatenate(([-1], occ)))
        croston = sizes / np.maximum(gaps, 1)
        last = croston[0]
        j = 0
        for i in range(n):
            if i in set(occ):
                last = 0.2 * croston[j] + 0.8 * last
                j += 1
            level[i] = last
    ax.plot(t, level, color=TEAL, lw=2.2, label="Croston-style level (schematic)")
    mean = np.full(n, demand.mean())
    ax.plot(t, mean, color=ORANGE, ls="--", lw=1.6, label="global mean (too high on zeros)")
    ax.set_title("Intermittent demand: zeros are the signal, not missingness", fontweight="bold", color=INK)
    ax.set_xlabel("month")
    ax.set_ylabel("units")
    ax.legend(frameon=False)
    ax.set_facecolor("white")
    ax.grid(True, axis="y", alpha=0.25)
    fig.text(0.5, 0.02, "croston_reg splits size and inter-arrival. Dense seasonal series belong on ETS / TBATS / Theta, not Croston.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "ch40_intermittent.png")


def coef_walk_plot():
    fig, ax = plt.subplots(figsize=(12.6, 5.0))
    fig.patch.set_facecolor("white")
    n = 36
    t = np.arange(n)
    true_beta = np.linspace(1.8, 0.4, n)
    rng = np.random.default_rng(7)
    walk = true_beta + rng.normal(0, 0.08, n)
    walk = np.clip(walk, 0.2, 2.0)
    ols = np.full(n, true_beta.mean())
    ax.plot(t, true_beta, color=SLATE, lw=2.0, label="true drifting β")
    ax.plot(t, walk, color=PURPLE, lw=2.2, label="dynamic_reg coef_trace (schematic)")
    ax.plot(t, ols, color=BLUE, ls="--", lw=1.8, label="linear_reg — one β for the window")
    ax.set_title("Walking coefficients vs a single OLS snapshot", fontweight="bold", color=INK)
    ax.set_xlabel("training time t")
    ax.set_ylabel("β_x1")
    ax.legend(frameon=False)
    ax.set_facecolor("white")
    ax.grid(True, alpha=0.25)
    fig.text(0.5, 0.02, "extract_outputs() coefficients = LAST t. Forecast beyond the window holds the last state; interval width still grows with random-walk variance.", ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, "ch41_coef_walk.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    pit_of_success()
    modelspec_contract()
    metric_set_bundle()
    tune_placeholder_flow()
    grid_regular_vs_random()
    workflowset_cross()
    encoding_methods()
    conformal_methods()
    dual_path()
    nested_skip()
    mlflow_loop()
    pfi_tornado_plot()
    selector_policy()
    catalog_dual_path()
    desirability_ramp()
    winkler_score_plot()
    intermittent_demand()
    coef_walk_plot()
    print("done — 18 figures in", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
