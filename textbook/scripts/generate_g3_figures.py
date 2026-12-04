# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate Autopilot Wave G3 teaching figures.

Original diagrams only — no fake product screenshots.
Palette matches generate_wave_c_figures.py (Streamlit textbook).
"""

from __future__ import annotations

import os
import shutil


def _copy2(src, dst):
    """copy2 that tolerates textbook-site/docs/images being a symlink to the same dir."""
    import os as _os
    if _os.path.exists(dst) and _os.path.samefile(src, dst):
        return dst
    return shutil.copy2(src, dst)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402

if str(_Path(__file__).resolve().parents[2]) not in _sys.path:
    _sys.path.insert(0, str(_Path(__file__).resolve().parents[2]))
from textbook.ddods_styling_guide.graphics import ayu_dark  # noqa: E402

ayu_dark.apply()  # DDODS ayu night-owl theme (book-wide since 2026-12-03)
from matplotlib.patches import FancyBboxPatch, RegularPolygon

OUT = os.path.join(os.path.dirname(__file__), "..", "textbook", "images")
SITE_OUT = os.path.join(
    os.path.dirname(__file__), "..", "..", "textbook-site", "docs", "images"
)
os.makedirs(OUT, exist_ok=True)
os.makedirs(SITE_OUT, exist_ok=True)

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
    _copy2(path, os.path.join(SITE_OUT, name))
    print("wrote", path)


def _card(ax, x, y, w, h, facecolor, edgecolor, title, subtitle=None, title_size=9.5, sub_size=7.5):
    radius = min(w, h) * 0.16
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
            y + h * 0.64,
            title,
            ha="center",
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=INK,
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
    ax.text(
        0.5,
        y,
        text,
        ha="center",
        va="center",
        fontsize=14.5,
        fontweight="bold",
        color=INK,
        transform=ax.transAxes,
    )


def _new(w=12.8, h=6.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    return fig, ax


def residual_boost_stack():
    """Stage-1 classical/linear/GAM + stage-2 residual correction."""
    fig, ax = _new(13.4, 6.6)
    _title(ax, "Hybrid residual-correction stack")
    ax.text(
        0.5,
        0.905,
        "ŷ = stage-1 prediction + stage-2 correction on residuals  ·  not NestedWorkflowFit.fit_residuals()",
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
        transform=ax.transAxes,
    )

    families = [
        (0.04, "lm_boost", "OLS / ridge / lasso", "XGBoost / LightGBM / CatBoost", BLUE_BG, BLUE),
        (0.23, "ets_boost", "ETS (error / trend / season)", "XGBoost remainder", TEAL_BG, TEAL),
        (0.42, "stl_boost", "STL trend + seasonal", "XGBoost remainder", PURPLE_BG, PURPLE),
        (0.61, "gam_boost", "LinearGAM first", "XGBoost remainder", ORANGE_BG, ORANGE),
        (0.80, "lm_gam", "Linear first (interpretable)", "LinearGAM on residuals", GREEN_BG, GREEN),
    ]
    for x, name, s1, s2, bg, edge in families:
        _card(ax, x, 0.62, 0.17, 0.22, bg, edge, name, s1 + "\n→ " + s2, title_size=10, sub_size=7)

    _card(
        ax,
        0.18,
        0.30,
        0.28,
        0.22,
        BLUE_BG,
        BLUE,
        "Stage 1",
        "classical / linear / GAM / STL / ETS\ncaptures the story you can name",
        title_size=11,
        sub_size=8,
    )
    _card(
        ax,
        0.54,
        0.30,
        0.28,
        0.22,
        ORANGE_BG,
        ORANGE,
        "Stage 2",
        "trees (or GAM) fit the leftover\nŷ = ŷ₁ + ŷ_resid",
        title_size=11,
        sub_size=8,
    )
    _arrow(ax, 0.47, 0.41, 0.53, 0.41)

    _card(
        ax,
        0.08,
        0.05,
        0.38,
        0.18,
        GRAY,
        SLATE,
        "Purpose-built *_boost / lm_gam",
        "raw-path predict_raw for TS hybrids; lm_gam is tabular",
        title_size=9.5,
        sub_size=7.5,
    )
    _card(
        ax,
        0.54,
        0.05,
        0.38,
        0.18,
        RED_BG,
        RED,
        "Not hybrid_model() for ARIMA/ETS",
        "generic combinator is tabular-only — ch 36 pitfall",
        title_size=9.5,
        sub_size=7.5,
    )
    _save(fig, "ch43_residual_boost_stack.png")


def mcp_tool_map():
    """15 modules, verified 90 @mcp.tool counts from py_mcp/tools."""
    fig, ax = _new(13.6, 7.0)
    _title(ax, "py_mcp tool map — 90 tools in 15 modules")
    ax.text(
        0.5,
        0.905,
        "Recount with mcp.list_tools() after a module lands  ·  stale 86 / 12 omitted agent, eda, governance",
        ha="center",
        va="center",
        fontsize=9,
        color=MUTED,
        transform=ax.transAxes,
    )

    modules = [
        # row 1 — discovery / data / fit
        (0.03, 0.70, "metadata", "10", "catalogs", BLUE_BG, BLUE),
        (0.22, 0.70, "data", "6", "load / profile", TEAL_BG, TEAL),
        (0.41, 0.70, "modeling", "7", "fit / forecast", GREEN_BG, GREEN),
        (0.60, 0.70, "recipes", "9", "prep / juice", PURPLE_BG, PURPLE),
        (0.79, 0.70, "tuning", "2", "grid → genetic", ORANGE_BG, ORANGE),
        # row 2 — evaluate / explain
        (0.03, 0.48, "evaluation", "4", "export / conformal", BLUE_BG, BLUE),
        (0.22, 0.48, "visualization", "1", "get_plot", TEAL_BG, TEAL),
        (0.41, 0.48, "interpretation", "1", "SHAP", GREEN_BG, GREEN),
        (0.60, 0.48, "advanced", "7", "nested / stacks", PURPLE_BG, PURPLE),
        (0.79, 0.48, "composition", "12", "atomic workflow", ORANGE_BG, ORANGE),
        # row 3 — scale-out + new modules
        (0.03, 0.26, "workflowsets", "18", "from_cross / rank", BLUE_BG, BLUE),
        (0.22, 0.26, "sensitivity", "4", "PFI / PDP / …", TEAL_BG, TEAL),
        (0.41, 0.26, "governance", "5", "vintage / StorySet", GREEN_BG, GREEN),
        (0.60, 0.26, "agent", "2", "tick / schedule hint", ORANGE_BG, ORANGE),
        (0.79, 0.26, "eda", "2", "panel / events", PURPLE_BG, PURPLE),
    ]
    for x, y, name, n, sub, bg, edge in modules:
        _card(ax, x, y, 0.17, 0.18, bg, edge, "%s  ·  %s" % (name, n), sub, title_size=9, sub_size=7.5)

    _card(
        ax,
        0.12,
        0.04,
        0.76,
        0.16,
        GRAY,
        SLATE,
        "Stateful chain: load_dataset → profile_for_modeling → build_and_fit_workflow → evaluate_model",
        "IDs live on AppState registries  ·  7 resources (models://catalog, …)  ·  6 prompts  ·  no in-process cron",
        title_size=10,
        sub_size=8,
    )
    _save(fig, "ch44_mcp_tool_map.png")


def _diamond(ax, cx, cy, r, facecolor, edgecolor):
    poly = RegularPolygon(
        (cx, cy),
        numVertices=4,
        radius=r,
        orientation=0.785398163,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.4,
        zorder=2,
    )
    ax.add_patch(poly)


def quantile_vs_conformal():
    """Decision tree: model-side quantiles vs wrap-any-model conformal."""
    fig, ax = _new(13.6, 7.2)
    _title(ax, "Quantile intervals vs conformal — pick a path")

    _diamond(ax, 0.50, 0.78, 0.095, ORANGE_BG, ORANGE)
    ax.text(
        0.50,
        0.78,
        "Need intervals\non a point model?",
        ha="center",
        va="center",
        fontsize=8.5,
        fontweight="bold",
        color=INK,
        zorder=3,
    )

    _card(
        ax,
        0.06,
        0.52,
        0.34,
        0.16,
        BLUE_BG,
        BLUE,
        "Yes — wrap any fitted workflow",
        "conformal_predict(alpha=, method=)\nCh 19: split / cv+ / jackknife+ / enbpi / auto",
        title_size=9.5,
        sub_size=7.5,
    )
    _card(
        ax,
        0.60,
        0.52,
        0.34,
        0.16,
        GREEN_BG,
        GREEN,
        "The model IS the quantile",
        "boost_tree(quantiles=) or quantile_reg\nasymmetric tails; can want to cross",
        title_size=9.5,
        sub_size=7.5,
    )
    _arrow(ax, 0.42, 0.74, 0.28, 0.69)
    _arrow(ax, 0.58, 0.74, 0.72, 0.69)
    ax.text(0.30, 0.71, "coverage contract", fontsize=7.5, color=MUTED, ha="center")
    ax.text(0.70, 0.71, "distributional story", fontsize=7.5, color=MUTED, ha="center")

    _card(
        ax,
        0.04,
        0.26,
        0.18,
        0.18,
        TEAL_BG,
        TEAL,
        "Score",
        "interval_coverage\ninterval_width\nwinkler_score",
        title_size=9,
        sub_size=7.5,
    )
    _card(
        ax,
        0.24,
        0.26,
        0.18,
        0.18,
        BLUE_BG,
        BLUE,
        "Guarantee",
        "finite-sample\ncoverage if\nexchangeable",
        title_size=9,
        sub_size=7.5,
    )
    _card(
        ax,
        0.58,
        0.26,
        0.18,
        0.18,
        GREEN_BG,
        GREEN,
        "Score",
        "pinball_loss\nquantile_score\n.pred_q05 / q50 / q95",
        title_size=9,
        sub_size=7.5,
    )
    _card(
        ax,
        0.78,
        0.26,
        0.18,
        0.18,
        ORANGE_BG,
        ORANGE,
        "Prefer",
        "quantiles=[…] on\none spec — not two\nset_args(quantile=)",
        title_size=9,
        sub_size=7.5,
    )

    _card(
        ax,
        0.10,
        0.04,
        0.80,
        0.16,
        GRAY,
        SLATE,
        "Both can coexist: fit a quantile model, then conformal_predict() if you still need a coverage wrap",
        "Ch 9 pinball  ·  Ch 19 conformal  ·  Ch 32 two-spec set_args  ·  Ch 36 .pred_q* catalog",
        title_size=10,
        sub_size=8,
    )
    _save(fig, "ch45_quantile_vs_conformal.png")


if __name__ == "__main__":
    residual_boost_stack()
    # mcp_tool_map()  # superseded by textbook-site/scripts/generate_ch44_tool_map.py (live tool counts)
    quantile_vs_conformal()
