"""
Generate concept diagrams 10-11 for the textbook.
  Diagram 10: ch20-bagging-overview.png  (Bagging / Random Forest)
  Diagram 11: ch20-boosting-overview.png (Boosting)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

# ── Shared palette & style ──────────────────────────────────────────
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "textbook" / "ddods_styling_guide" / "graphics"))
import ayu_dark  # noqa: E402  DDODS ayu night-owl theme (shared with textbook/scripts)
ayu_dark.apply()

COLORS = dict(ayu_dark.COLORS)  # ayu night-owl palette

OUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'docs', 'assets', 'images', 'concepts',
)
os.makedirs(OUT_DIR, exist_ok=True)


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
        'savefig.pad_inches': 0.3,
    })


def add_rounded_box(ax, x, y, w, h, text, facecolor, edgecolor='#555555',
                     fontsize=10, fontweight='normal', text_color='#2C3E50',
                     linewidth=1.2, alpha=1.0):
    """Draw a rounded rectangle with centered text."""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.12",
        facecolor=facecolor, edgecolor=edgecolor,
        linewidth=linewidth, alpha=alpha,
        transform=ax.transData, zorder=2,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha='center', va='center',
        fontsize=fontsize, fontweight=fontweight,
        color=text_color, zorder=3,
    )
    return box


def draw_arrow(ax, x_start, y_start, x_end, y_end, color='#95A5A6',
               linewidth=1.5, style='->', mutation_scale=14):
    """Draw a straight arrow between two points."""
    arrow = FancyArrowPatch(
        (x_start, y_start), (x_end, y_end),
        arrowstyle=style, color=color,
        linewidth=linewidth, mutation_scale=mutation_scale,
        zorder=1,
    )
    ax.add_patch(arrow)
    return arrow


def draw_mini_tree(ax, cx, cy, scale=1.0):
    """Draw a tiny decision tree icon (1 root, 2 leaves)."""
    r = 0.08 * scale
    spread_x = 0.22 * scale
    drop_y = 0.22 * scale

    # root node
    root = plt.Circle((cx, cy), r, color=COLORS['dark'], zorder=4)
    ax.add_patch(root)

    # left leaf
    lx, ly = cx - spread_x, cy - drop_y
    left = plt.Circle((lx, ly), r * 0.8, color=COLORS['green'], zorder=4)
    ax.add_patch(left)
    ax.plot([cx, lx], [cy - r, ly + r * 0.8], color=COLORS['dark'],
            linewidth=1.2, zorder=3)

    # right leaf
    rx, ry = cx + spread_x, cy - drop_y
    right = plt.Circle((rx, ry), r * 0.8, color=COLORS['green'], zorder=4)
    ax.add_patch(right)
    ax.plot([cx, rx], [cy - r, ry + r * 0.8], color=COLORS['dark'],
            linewidth=1.2, zorder=3)


# ====================================================================
# Diagram 10: Bagging Overview
# ====================================================================
def diagram_10_bagging():
    setup_style()
    fig, ax = plt.subplots(figsize=(15, 6))
    ax.set_xlim(-0.5, 14.5)
    ax.set_ylim(-0.5, 5.5)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title
    ax.text(7.0, 5.3, "Bagging: Bootstrap Aggregating",
            ha='center', va='center', fontsize=16, fontweight='bold',
            color=COLORS['dark'])

    # ── Column 1: Training Data ──
    td_x, td_y, td_w, td_h = 0.0, 0.8, 1.8, 3.2
    add_rounded_box(ax, td_x, td_y, td_w, td_h,
                    "Training\nData\n(n rows)",
                    facecolor=COLORS['teal'], edgecolor='#00796B',
                    fontsize=12, fontweight='bold', text_color='white')

    # ── Column 2: Bootstrap Samples ──
    bs_x, bs_w, bs_h = 3.5, 1.8, 0.8
    bs_ys = [3.2, 2.0, 0.8]            # top, mid, bottom
    bs_labels = ["Bootstrap\nSample 1", "Bootstrap\nSample 2", "Bootstrap\nSample 3"]

    for i, (by, lbl) in enumerate(zip(bs_ys, bs_labels)):
        add_rounded_box(ax, bs_x, by, bs_w, bs_h, lbl,
                        facecolor=COLORS['light_blue'], edgecolor=ayu_dark.AYU_BLUE,
                        fontsize=10)
        # fan-out arrow from Training Data
        draw_arrow(ax,
                   td_x + td_w + 0.08, td_y + td_h / 2,
                   bs_x - 0.08, by + bs_h / 2,
                   color=COLORS['gray'], linewidth=1.5)

    # ── Column 3: Individual Trees ──
    tr_x, tr_w, tr_h = 7.0, 1.8, 0.8
    tr_labels = ["Tree 1", "Tree 2", "Tree 3"]

    for i, (by, lbl) in enumerate(zip(bs_ys, tr_labels)):
        add_rounded_box(ax, tr_x, by, tr_w, tr_h, "",
                        facecolor=COLORS['light_green'], edgecolor=ayu_dark.AYU_GREEN,
                        fontsize=10)
        # mini tree icon (shifted slightly left of center to leave room for label)
        draw_mini_tree(ax, tr_x + tr_w * 0.38, by + tr_h * 0.55, scale=0.7)
        # label to the right of the tree icon
        ax.text(tr_x + tr_w * 0.72, by + tr_h * 0.5, lbl,
                ha='center', va='center', fontsize=10, color=COLORS['dark'],
                zorder=4)
        # arrow from bootstrap sample to tree
        draw_arrow(ax,
                   bs_x + bs_w + 0.08, by + bs_h / 2,
                   tr_x - 0.08, by + tr_h / 2,
                   color=COLORS['gray'], linewidth=1.3)

    # ── Column 4: Aggregation ──
    ag_x, ag_w, ag_h = 10.2, 1.9, 2.0
    ag_y = bs_ys[1] + bs_h / 2 - ag_h / 2      # vertically centered
    add_rounded_box(ax, ag_x, ag_y, ag_w, ag_h,
                    "Average\n(Regression)\nor Vote\n(Classification)",
                    facecolor=COLORS['green'], edgecolor='#27AE60',
                    fontsize=10, fontweight='bold', text_color='white')

    for by in bs_ys:
        draw_arrow(ax,
                   tr_x + tr_w + 0.08, by + tr_h / 2,
                   ag_x - 0.08, ag_y + ag_h / 2,
                   color=COLORS['gray'], linewidth=1.3)

    # ── Final Prediction ──
    fp_x, fp_w, fp_h = 13.0, 1.3, 1.0
    fp_y = ag_y + ag_h / 2 - fp_h / 2
    add_rounded_box(ax, fp_x, fp_y, fp_w, fp_h,
                    "Final\nPrediction",
                    facecolor=COLORS['dark'], edgecolor='#1A252F',
                    fontsize=11, fontweight='bold', text_color='white')
    draw_arrow(ax,
               ag_x + ag_w + 0.08, ag_y + ag_h / 2,
               fp_x - 0.08, fp_y + fp_h / 2,
               color=COLORS['dark'], linewidth=2.0, mutation_scale=16)

    path = os.path.join(OUT_DIR, 'ch20-bagging-overview.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ====================================================================
# Diagram 11: Boosting Overview
# ====================================================================
def diagram_11_boosting():
    setup_style()
    fig, ax = plt.subplots(figsize=(14, 10))
    ax.set_xlim(-0.5, 13.5)
    ax.set_ylim(-1.8, 9.0)
    ax.set_aspect('equal')
    ax.axis('off')

    # Title
    ax.text(6.5, 8.7, "Boosting: Sequential Error Correction",
            ha='center', va='center', fontsize=16, fontweight='bold',
            color=COLORS['dark'])

    # Layout constants
    row_ys = [6.8, 4.2, 1.6]           # vertical centre of each row
    box_h = 1.1
    half_h = box_h / 2

    # Progressively sized correct / wrong boxes
    correct_ws = [1.6, 1.9, 2.2]       # growing
    wrong_ws   = [1.0, 0.7, 0.45]      # shrinking

    # Coral accent intensity on data boxes (more coral = more reweighting)
    data_accents = [
        COLORS['light_blue'],           # Row 1: plain data
        ayu_dark.COLORS["light_purple"],                      # Row 2: slight coral tint
        ayu_dark.COLORS["light_red"],                      # Row 3: stronger coral tint
    ]
    data_labels = ["Data", "Reweighted\nData", "Reweighted\nData"]

    for i, (cy, dcolor, dlabel) in enumerate(
            zip(row_ys, data_accents, data_labels)):

        y0 = cy - half_h

        # ── Data box ──
        dx, dw = 0.0, 1.6
        add_rounded_box(ax, dx, y0, dw, box_h, dlabel,
                        facecolor=dcolor, edgecolor=ayu_dark.AYU_BLUE,
                        fontsize=10, fontweight='bold')

        # Arrow data -> model
        mx, mw = 3.0, 1.5
        draw_arrow(ax, dx + dw + 0.08, cy, mx - 0.08, cy,
                   color=COLORS['gray'], linewidth=1.5)

        # ── Model box ──
        model_label = f"Model {i+1}\n(weak)"
        add_rounded_box(ax, mx, y0, mw, box_h, model_label,
                        facecolor=COLORS['purple'], edgecolor='#8E44AD',
                        fontsize=10, fontweight='bold', text_color='white')

        # Arrow model -> results
        rx_start = mx + mw + 0.08
        rx = 5.8
        draw_arrow(ax, rx_start, cy, rx - 0.08, cy,
                   color=COLORS['gray'], linewidth=1.5)

        # ── Correct box ──
        cw = correct_ws[i]
        ch = box_h
        cx = rx
        add_rounded_box(ax, cx, y0, cw, ch, "Correct  \u2713",
                        facecolor=COLORS['light_green'], edgecolor='#66BB6A',
                        fontsize=10, fontweight='bold',
                        text_color='#2E7D32')

        # ── Wrong box ──
        ww = wrong_ws[i]
        wh = box_h * (0.75 - 0.12 * i)         # shrinking height too
        wx = cx + cw + 0.25
        wy = cy - wh / 2
        add_rounded_box(ax, wx, wy, ww, wh, "Wrong\n\u2717",
                        facecolor=COLORS['light_red'], edgecolor='#EF5350',
                        fontsize=9, fontweight='bold',
                        text_color='#C62828')

        # ── Curved feedback arrow to next row ──
        if i < 2:
            next_cy = row_ys[i + 1]
            arrow_start_x = wx + ww / 2
            arrow_start_y = wy
            arrow_end_x = dx + dw / 2
            arrow_end_y = next_cy + half_h + 0.08

            arrow = FancyArrowPatch(
                (arrow_start_x, arrow_start_y),
                (arrow_end_x, arrow_end_y),
                connectionstyle="arc3,rad=0.35",
                arrowstyle='->', color=COLORS['coral'],
                linewidth=2.0, linestyle='--',
                mutation_scale=14, zorder=1,
            )
            ax.add_patch(arrow)

            # label on the curved arrow
            mid_x = (arrow_start_x + arrow_end_x) / 2 + 0.6
            mid_y = (arrow_start_y + arrow_end_y) / 2
            ax.text(mid_x, mid_y, "Reweight\nerrors",
                    ha='center', va='center', fontsize=8,
                    color=COLORS['coral'], fontstyle='italic', zorder=4)

    # ── Final combination bar ──
    bar_y = -0.9
    bar_h = 0.9
    bar_x = 0.0
    bar_w = 12.5
    add_rounded_box(ax, bar_x, bar_y, bar_w, bar_h,
                    r"Combine:  $\alpha_1$" + u"\u00B7Model 1  +  "
                    r"$\alpha_2$" + u"\u00B7Model 2  +  "
                    r"$\alpha_3$" + u"\u00B7Model 3   \u2192   Strong Learner",
                    facecolor=COLORS['teal'], edgecolor='#00796B',
                    fontsize=12, fontweight='bold', text_color='white',
                    linewidth=1.6)

    # Arrows from each model down to the combination bar
    for i, cy in enumerate(row_ys):
        model_cx = 3.0 + 1.5 / 2
        draw_arrow(ax, model_cx, cy - half_h - 0.05,
                   model_cx, bar_y + bar_h + 0.08,
                   color=COLORS['gray'], linewidth=1.0,
                   style='->', mutation_scale=10)

    path = os.path.join(OUT_DIR, 'ch20-boosting-overview.png')
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f"Saved: {path}")


# ====================================================================
if __name__ == '__main__':
    diagram_10_bagging()
    diagram_11_boosting()
    print("\nAll diagrams generated.")
