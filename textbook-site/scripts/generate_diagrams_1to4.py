"""
Generate concept diagrams 1-4 for the textbook.

Diagrams:
  1. ch12-overfitting-polynomial.png  - Bias-Variance Trade-off
  2. ch09-r-squared-misleading.png    - Why R² alone is misleading
  3. ch18-model-interpretability.png  - SHAP values explainer
  4. ch06-linear-reg-assumptions.png  - Linear Regression Assumptions
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

# ---------------------------------------------------------------------------
# Shared style
# ---------------------------------------------------------------------------
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "textbook" / "ddods_styling_guide" / "graphics"))
import ayu_dark  # noqa: E402  DDODS ayu night-owl theme (shared with textbook/scripts)
ayu_dark.apply()

COLORS = dict(ayu_dark.COLORS)  # ayu night-owl palette

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "docs", "assets", "images", "concepts",
)
os.makedirs(OUT_DIR, exist_ok=True)


SAVEFIG_KWARGS = dict(dpi=150, bbox_inches='tight', pad_inches=0.3, facecolor=ayu_dark.AYU_BG)


def setup_style():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.size': 11,
        'axes.spines.top': False,
        'axes.spines.right': False,
        'figure.facecolor': ayu_dark.AYU_BG,
        'axes.facecolor': ayu_dark.AYU_PANEL,
        'savefig.facecolor': ayu_dark.AYU_BG,
        'savefig.dpi': 150,
    })


# ===================================================================
# Diagram 1 - ch12-overfitting-polynomial.png
# ===================================================================
def diagram1():
    setup_style()
    rng = np.random.default_rng(42)
    x = np.sort(rng.uniform(0, 1, 30))
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 30)
    x_smooth = np.linspace(0, 1, 200)

    degrees = [1, 3, 15]
    titles = ["Degree 1 (Underfit)", "Degree 3 (Good Fit)", "Degree 15 (Overfit)"]

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle("The Bias\u2013Variance Trade-off", fontsize=16, fontweight='bold', y=1.02)

    for ax, deg, title in zip(axes, degrees, titles):
        coeffs = np.polyfit(x, y, deg)
        poly = np.poly1d(coeffs)
        y_pred_train = poly(x)
        rmse = np.sqrt(np.mean((y - y_pred_train) ** 2))

        ax.scatter(x, y, color=COLORS['teal'], s=40, zorder=5, edgecolors='white', linewidth=0.5)
        y_smooth = poly(x_smooth)
        # Clip extreme overfit values for display
        y_smooth_clipped = np.clip(y_smooth, -2.5, 2.5)
        ax.plot(x_smooth, y_smooth_clipped, color=COLORS['coral'], linewidth=2.5)

        ax.set_title(title, fontsize=13, fontweight='bold', pad=8)
        ax.set_ylim(-2.2, 2.2)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.annotate(
            f"Train RMSE = {rmse:.3f}",
            xy=(0.5, 0.02), xycoords='axes fraction', ha='center',
            fontsize=10, color=COLORS['dark'],
            bbox=dict(boxstyle='round,pad=0.3', fc=ayu_dark.COLORS["light_amber"], ec=COLORS['amber'], lw=1),
        )

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ch12-overfitting-polynomial.png")
    fig.savefig(path, **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f"  [1] Saved {path}")


# ===================================================================
# Diagram 2 - ch09-r-squared-misleading.png
# ===================================================================
def diagram2():
    setup_style()
    rng = np.random.default_rng(42)
    x = np.linspace(-3, 3, 50)
    y = 0.5 * x ** 2 + rng.normal(0, 1, 50)

    # Linear fit
    lin_coeffs = np.polyfit(x, y, 1)
    lin_pred = np.polyval(lin_coeffs, x)
    ss_res_lin = np.sum((y - lin_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2_lin = 1 - ss_res_lin / ss_tot
    resid_lin = y - lin_pred

    # Quadratic fit
    quad_coeffs = np.polyfit(x, y, 2)
    quad_pred = np.polyval(quad_coeffs, x)
    ss_res_quad = np.sum((y - quad_pred) ** 2)
    r2_quad = 1 - ss_res_quad / ss_tot
    resid_quad = y - quad_pred

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))

    # --- Top-left: linear scatter + fit ---
    ax = axes[0, 0]
    ax.scatter(x, y, color=COLORS['coral'], s=30, alpha=0.7, zorder=5, edgecolors='white', linewidth=0.5)
    ax.plot(x, lin_pred, color=COLORS['dark'], linewidth=2)
    ax.set_title(f"Linear Fit (R\u00b2 = {r2_lin:.3f})", fontsize=12, fontweight='bold')
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # --- Top-right: linear residuals ---
    ax = axes[0, 1]
    ax.scatter(lin_pred, resid_lin, color=COLORS['coral'], s=30, alpha=0.7, edgecolors='white', linewidth=0.5)
    ax.axhline(0, color=COLORS['gray'], linestyle='--', linewidth=1)
    ax.set_title("Residuals: Pattern!", fontsize=12, fontweight='bold', color=COLORS['coral'])
    ax.set_xlabel("Fitted")
    ax.set_ylabel("Residual")

    # Annotation box top
    fig.text(
        0.5, 0.52,
        "High R\u00b2 \u2260 Good Model",
        ha='center', va='center', fontsize=13, fontweight='bold', color='white',
        bbox=dict(boxstyle='round,pad=0.5', fc=COLORS['coral'], ec='none', alpha=0.9),
    )

    # --- Bottom-left: quadratic scatter + fit ---
    ax = axes[1, 0]
    ax.scatter(x, y, color=COLORS['green'], s=30, alpha=0.7, zorder=5, edgecolors='white', linewidth=0.5)
    x_sort = np.argsort(x)
    ax.plot(x[x_sort], quad_pred[x_sort], color=COLORS['dark'], linewidth=2)
    ax.set_title(f"Quadratic Fit (R\u00b2 = {r2_quad:.3f})", fontsize=12, fontweight='bold')
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    # --- Bottom-right: quadratic residuals ---
    ax = axes[1, 1]
    ax.scatter(quad_pred, resid_quad, color=COLORS['green'], s=30, alpha=0.7, edgecolors='white', linewidth=0.5)
    ax.axhline(0, color=COLORS['gray'], linestyle='--', linewidth=1)
    ax.set_title("Residuals: Random \u2713", fontsize=12, fontweight='bold', color=COLORS['green'])
    ax.set_xlabel("Fitted")
    ax.set_ylabel("Residual")

    # Annotation box bottom
    fig.text(
        0.5, 0.03,
        "Check residuals!",
        ha='center', va='center', fontsize=13, fontweight='bold', color='white',
        bbox=dict(boxstyle='round,pad=0.5', fc=COLORS['green'], ec='none', alpha=0.9),
    )

    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    path = os.path.join(OUT_DIR, "ch09-r-squared-misleading.png")
    fig.savefig(path, **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f"  [2] Saved {path}")


# ===================================================================
# Diagram 3 - ch18-model-interpretability.png
# ===================================================================
def _add_rounded_box(ax, x, y, w, h, text, fc, ec, text_color='black',
                     fontsize=12, fontweight='normal', ha='center', va='center'):
    """Add a rounded-rectangle box with centered text."""
    box = FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.15", facecolor=ayu_dark.fill(fc), edgecolor=ec, linewidth=2,
        transform=ax.transData, zorder=3,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha=ha, va=va, fontsize=fontsize, fontweight=fontweight,
            color=text_color, zorder=4)
    return box


def _add_arrow(ax, x_start, y_start, x_end, y_end, color='#2C3E50', style='->', lw=2, ls='-'):
    """Add a fancy arrow between two points."""
    arrow = FancyArrowPatch(
        (x_start, y_start), (x_end, y_end),
        arrowstyle=style, color=color, linewidth=lw, linestyle=ls,
        mutation_scale=18, zorder=2,
    )
    ax.add_patch(arrow)
    return arrow


def diagram3():
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # --- Main horizontal flow ---
    # Input Data box
    _add_rounded_box(ax, 2, 4.5, 2.2, 1.2,
                     "Input Data\n(features)",
                     fc=COLORS['light_blue'], ec=COLORS['blue'], fontsize=13, fontweight='bold')
    # Arrow
    _add_arrow(ax, 3.2, 4.5, 4.3, 4.5)

    # Black-Box Model box
    _add_rounded_box(ax, 5.8, 4.5, 2.4, 1.2,
                     "Black-Box\nModel",
                     fc=COLORS['dark'], ec=COLORS['dark'], text_color='white',
                     fontsize=14, fontweight='bold')
    # Arrow
    _add_arrow(ax, 7.1, 4.5, 8.2, 4.5)

    # Prediction box
    _add_rounded_box(ax, 9.6, 4.5, 2.2, 1.2,
                     "Prediction\n$120k",
                     fc=COLORS['light_green'], ec=COLORS['green'],
                     fontsize=13, fontweight='bold')

    # --- "But WHY?" callout below the model ---
    _add_rounded_box(ax, 5.8, 2.8, 2.0, 0.8,
                     "But WHY?",
                     fc=COLORS['light_red'], ec=COLORS['coral'],
                     fontsize=14, fontweight='bold', text_color=COLORS['coral'])

    # Dashed arrow from "But WHY?" down to SHAP box
    _add_arrow(ax, 5.8, 2.35, 5.8, 1.85, color=COLORS['coral'], ls='--')

    # --- SHAP Values box ---
    # Draw box with no text, then add title + body separately
    shap_box = FancyBboxPatch(
        (5.8 - 2.8 / 2, 0.9 - 1.6 / 2), 2.8, 1.6,
        boxstyle="round,pad=0.15", facecolor=ayu_dark.COLORS["light_teal"], edgecolor=COLORS['teal'],
        linewidth=2, zorder=3,
    )
    ax.add_patch(shap_box)
    # Bold title at top of box
    ax.text(5.8, 1.52, "SHAP Values", ha='center', va='center',
            fontsize=13, fontweight='bold', color=COLORS['teal'], zorder=4)
    # Feature breakdown lines below title
    shap_body = "location:  +$15k\nsqft:        +$12k\nage:          \u2212$7k"
    ax.text(5.8, 0.7, shap_body, ha='center', va='center',
            fontsize=11, fontweight='normal', color=COLORS['dark'], zorder=4,
            family='monospace')

    path = os.path.join(OUT_DIR, "ch18-model-interpretability.png")
    fig.savefig(path, **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f"  [3] Saved {path}")


# ===================================================================
# Diagram 4 - ch06-linear-reg-assumptions.png
# ===================================================================
def diagram4():
    setup_style()
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # Title
    ax.text(7, 4.7, "Linear Regression: Check Your Assumptions",
            ha='center', va='center', fontsize=16, fontweight='bold', color=COLORS['dark'])

    assumption_labels = ["Linearity", "Independence", "Homoscedasticity", "Normality"]

    # ---- Row 1 (Model A) - all pass ----
    row_y = 3.3

    # Model A box
    _add_rounded_box(ax, 1.3, row_y, 2.0, 0.9,
                     "Model A", fc=ayu_dark.COLORS["light_teal"], ec=COLORS['teal'],
                     fontsize=13, fontweight='bold', text_color=COLORS['teal'])
    # Arrow from Model A to first circle
    _add_arrow(ax, 2.4, row_y, 3.4, row_y, color=COLORS['gray'])

    circle_xs = [4.2, 6.0, 7.8, 9.6]
    for i, cx in enumerate(circle_xs):
        circle = plt.Circle((cx, row_y), 0.38, fc=COLORS['light_green'], ec=COLORS['green'],
                            linewidth=2, zorder=3, transform=ax.transData)
        ax.add_patch(circle)
        ax.text(cx, row_y, "\u2713", ha='center', va='center', fontsize=18,
                fontweight='bold', color=COLORS['green'], zorder=4)
        ax.text(cx, row_y - 0.58, assumption_labels[i], ha='center', va='top',
                fontsize=9, color=COLORS['dark'])
        # Arrows between circles
        if i < len(circle_xs) - 1:
            _add_arrow(ax, cx + 0.45, row_y, circle_xs[i + 1] - 0.45, row_y, color=COLORS['gray'])

    # Arrow to result
    _add_arrow(ax, 10.05, row_y, 11.0, row_y, color=COLORS['gray'])

    # Reliable box
    _add_rounded_box(ax, 12.2, row_y, 2.0, 0.9,
                     "Reliable \u2713", fc=COLORS['light_green'], ec=COLORS['green'],
                     fontsize=13, fontweight='bold', text_color=COLORS['green'])

    # ---- Row 2 (Model B) - two fail ----
    row_y = 1.3

    # Model B box
    _add_rounded_box(ax, 1.3, row_y, 2.0, 0.9,
                     "Model B", fc=COLORS['light_red'], ec=COLORS['coral'],
                     fontsize=13, fontweight='bold', text_color=COLORS['coral'])
    # Arrow
    _add_arrow(ax, 2.4, row_y, 3.4, row_y, color=COLORS['gray'])

    row2_pass = [True, True, False, False]
    for i, cx in enumerate(circle_xs):
        if row2_pass[i]:
            fc, ec_c, symbol, sym_color = COLORS['light_green'], COLORS['green'], "\u2713", COLORS['green']
        else:
            fc, ec_c, symbol, sym_color = COLORS['light_red'], COLORS['coral'], "\u2717", COLORS['coral']

        circle = plt.Circle((cx, row_y), 0.38, fc=fc, ec=ec_c,
                            linewidth=2, zorder=3, transform=ax.transData)
        ax.add_patch(circle)
        ax.text(cx, row_y, symbol, ha='center', va='center', fontsize=18,
                fontweight='bold', color=sym_color, zorder=4)
        ax.text(cx, row_y - 0.58, assumption_labels[i], ha='center', va='top',
                fontsize=9, color=COLORS['dark'])
        if i < len(circle_xs) - 1:
            _add_arrow(ax, cx + 0.45, row_y, circle_xs[i + 1] - 0.45, row_y, color=COLORS['gray'])

    # Arrow to result
    _add_arrow(ax, 10.05, row_y, 11.0, row_y, color=COLORS['gray'])

    # Unreliable box
    _add_rounded_box(ax, 12.2, row_y, 2.0, 0.9,
                     "Unreliable \u2717", fc=COLORS['light_red'], ec=COLORS['coral'],
                     fontsize=13, fontweight='bold', text_color=COLORS['coral'])

    path = os.path.join(OUT_DIR, "ch06-linear-reg-assumptions.png")
    fig.savefig(path, **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f"  [4] Saved {path}")


# ===================================================================
# Main
# ===================================================================
if __name__ == "__main__":
    print("Generating concept diagrams 1-4 ...")
    diagram1()
    diagram2()
    diagram3()
    diagram4()
    print("Done. All 4 diagrams saved.")
