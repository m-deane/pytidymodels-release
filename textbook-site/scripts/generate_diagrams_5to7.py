"""
Generate concept diagrams 5-7 for the textbook.
  Diagram 5: ch19-conformal-prediction.png
  Diagram 6: ch14-bayesian-opt-concept.png
  Diagram 7: ch16-pca-overview.png
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import os

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "textbook" / "ddods_styling_guide" / "graphics"))
import ayu_dark  # noqa: E402  DDODS ayu night-owl theme (shared with textbook/scripts)
ayu_dark.apply()

COLORS = dict(ayu_dark.COLORS)  # ayu night-owl palette

OUTPUT_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'docs', 'assets', 'images', 'concepts'
)
os.makedirs(OUTPUT_DIR, exist_ok=True)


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


# ---------------------------------------------------------------------------
# Diagram 5: Conformal Prediction
# ---------------------------------------------------------------------------
def draw_conformal_prediction():
    setup_style()
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')

    # Title
    ax.text(6, 6.6, 'Conformal Prediction: Honest Uncertainty',
            ha='center', va='center', fontsize=18, fontweight='bold',
            color=COLORS['dark'])

    # --- LEFT section: 4x5 grid of prediction squares ---
    grid_x0, grid_y0 = 0.8, 2.8
    sq_size = 0.55
    gap = 0.12
    special_row, special_col = 1, 2  # row 2, col 3 (0-indexed)

    for row in range(4):
        for col in range(5):
            x = grid_x0 + col * (sq_size + gap)
            y = grid_y0 + (3 - row) * (sq_size + gap)

            if row == special_row and col == special_col:
                color = COLORS['coral']
            else:
                color = COLORS['light_blue']

            rect = FancyBboxPatch(
                (x, y), sq_size, sq_size,
                boxstyle="round,pad=0.05",
                facecolor=ayu_dark.fill(color), edgecolor='white', linewidth=1.5
            )
            ax.add_patch(rect)

            if row == special_row and col == special_col:
                ax.text(x + sq_size / 2, y + sq_size / 2, '?',
                        ha='center', va='center', fontsize=16,
                        fontweight='bold', color='white')

    # --- RIGHT section: speech bubble ---
    bubble_x, bubble_y = 6.2, 4.0
    bubble_w, bubble_h = 4.8, 2.0

    bubble = FancyBboxPatch(
        (bubble_x, bubble_y), bubble_w, bubble_h,
        boxstyle="round,pad=0.3",
        facecolor=ayu_dark.AYU_PANEL_HI, edgecolor=COLORS['gray'], linewidth=2
    )
    ax.add_patch(bubble)

    # Small triangle pointer on the left side of the bubble
    tri_x = bubble_x
    tri_y = bubble_y + bubble_h / 2
    triangle = plt.Polygon(
        [[tri_x, tri_y], [tri_x - 0.35, tri_y + 0.15], [tri_x - 0.35, tri_y - 0.15]],
        closed=True, facecolor=ayu_dark.AYU_PANEL_HI, edgecolor=COLORS['gray'], linewidth=2,
        zorder=3
    )
    ax.add_patch(triangle)
    # Cover the edge where triangle meets bubble
    cover = plt.Polygon(
        [[tri_x + 0.02, tri_y - 0.18], [tri_x + 0.02, tri_y + 0.18],
         [tri_x - 0.02, tri_y + 0.18], [tri_x - 0.02, tri_y - 0.18]],
        closed=True, facecolor=ayu_dark.AYU_PANEL_HI, edgecolor=ayu_dark.AYU_PANEL_HI, linewidth=0, zorder=4
    )
    ax.add_patch(cover)

    ax.text(bubble_x + bubble_w / 2, bubble_y + bubble_h / 2 + 0.15,
            "I know ~5% are wrong...", ha='center', va='center',
            fontsize=14, fontstyle='italic', color=COLORS['dark'])
    ax.text(bubble_x + bubble_w / 2, bubble_y + bubble_h / 2 - 0.35,
            "but WHICH ones?", ha='center', va='center',
            fontsize=14, fontweight='bold', color=COLORS['coral'])

    # --- BELOW: conformal interval concept ---
    ci_y = 1.2
    pred_x = 6.0
    lo_x = 3.0
    hi_x = 9.0

    # Main horizontal bracket line
    ax.plot([lo_x, hi_x], [ci_y, ci_y], color=COLORS['teal'],
            linewidth=3, solid_capstyle='round')
    # Left cap
    ax.plot([lo_x, lo_x], [ci_y - 0.15, ci_y + 0.15],
            color=COLORS['teal'], linewidth=3, solid_capstyle='round')
    # Right cap
    ax.plot([hi_x, hi_x], [ci_y - 0.15, ci_y + 0.15],
            color=COLORS['teal'], linewidth=3, solid_capstyle='round')

    # Dashed lines from prediction to interval edges
    ax.plot([pred_x, lo_x], [ci_y + 0.5, ci_y + 0.05],
            color=COLORS['teal'], linewidth=1.5, linestyle='--', alpha=0.6)
    ax.plot([pred_x, hi_x], [ci_y + 0.5, ci_y + 0.05],
            color=COLORS['teal'], linewidth=1.5, linestyle='--', alpha=0.6)

    # Prediction dot
    ax.plot(pred_x, ci_y + 0.55, 'o', color=COLORS['teal'],
            markersize=10, zorder=5)
    ax.text(pred_x, ci_y + 0.85, 'pred = 150', ha='center', va='bottom',
            fontsize=12, fontweight='bold', color=COLORS['teal'])

    # Interval endpoints
    ax.text(lo_x, ci_y - 0.35, '[125', ha='center', va='top',
            fontsize=12, fontweight='bold', color=COLORS['teal'])
    ax.text(hi_x, ci_y - 0.35, '175]', ha='center', va='top',
            fontsize=12, fontweight='bold', color=COLORS['teal'])

    # Label below
    ax.text(pred_x, ci_y - 0.75, '95% Prediction Interval', ha='center', va='top',
            fontsize=13, fontweight='bold', color=COLORS['dark'])

    path = os.path.join(OUTPUT_DIR, 'ch19-conformal-prediction.png')
    fig.savefig(path, bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    print(f'  Created: {path}')


# ---------------------------------------------------------------------------
# Diagram 6: Bayesian Optimization
# ---------------------------------------------------------------------------
def draw_bayesian_opt():
    setup_style()
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 6)
    ax.axis('off')

    # Title
    ax.text(7, 5.6, 'Bayesian Optimization: Smart Search',
            ha='center', va='center', fontsize=18, fontweight='bold',
            color=COLORS['dark'])

    # --- LEFT: Hyperparameter Space grid ---
    left_cx, left_cy = 2.5, 2.8
    grid_spacing = 0.75
    np.random.seed(42)
    radii_left = 0.22 + np.random.uniform(-0.06, 0.06, size=(4, 4))

    for row in range(4):
        for col in range(4):
            x = left_cx - 1.125 + col * grid_spacing
            y = left_cy - 1.125 + row * grid_spacing
            r = radii_left[row, col]
            circle = plt.Circle((x, y), r, facecolor=COLORS['blue'],
                                edgecolor='white', linewidth=1.5, alpha=0.85)
            ax.add_patch(circle)

    ax.text(left_cx, left_cy - 1.85, 'Hyperparameter\nSpace',
            ha='center', va='top', fontsize=12, fontweight='bold',
            color=COLORS['dark'])

    # --- CENTER: Train & Evaluate box ---
    ctr_x, ctr_y = 7.0, 2.8
    box_w, box_h = 2.2, 1.2
    center_box = FancyBboxPatch(
        (ctr_x - box_w / 2, ctr_y - box_h / 2), box_w, box_h,
        boxstyle="round,pad=0.2",
        facecolor=COLORS['teal'], edgecolor='white', linewidth=2
    )
    ax.add_patch(center_box)
    ax.text(ctr_x, ctr_y, 'Train &\nEvaluate', ha='center', va='center',
            fontsize=14, fontweight='bold', color='white')

    # --- RIGHT: Surrogate Guides Search grid ---
    right_cx, right_cy = 11.5, 2.8
    best_row, best_col = 2, 1  # the "best found" one

    for row in range(4):
        for col in range(4):
            x = right_cx - 1.125 + col * grid_spacing
            y = right_cy - 1.125 + row * grid_spacing

            if row == best_row and col == best_col:
                r = 0.30
                color = COLORS['green']
                alpha = 1.0
            else:
                r = 0.20
                color = COLORS['gray']
                alpha = 0.55

            circle = plt.Circle((x, y), r, facecolor=ayu_dark.fill(color),
                                edgecolor='white', linewidth=1.5, alpha=alpha)
            ax.add_patch(circle)

    ax.text(right_cx, right_cy - 1.85, 'Surrogate\nGuides Search',
            ha='center', va='top', fontsize=12, fontweight='bold',
            color=COLORS['dark'])

    # Annotation for best circle
    best_x = right_cx - 1.125 + best_col * grid_spacing
    best_y = right_cy - 1.125 + best_row * grid_spacing
    ax.annotate(
        'Best found \u2605',
        xy=(best_x + 0.30, best_y + 0.15),
        xytext=(best_x + 1.1, best_y + 0.9),
        fontsize=11, fontweight='bold', color=COLORS['green'],
        arrowprops=dict(arrowstyle='->', color=COLORS['green'], lw=1.8),
        ha='center', va='center'
    )

    # --- Bidirectional arrows ---
    arrow_style = "Simple,tail_width=4,head_width=12,head_length=8"

    # Left -> Center
    arr1 = FancyArrowPatch(
        (left_cx + 1.4, ctr_y + 0.15),
        (ctr_x - box_w / 2 - 0.15, ctr_y + 0.15),
        arrowstyle=arrow_style, color=COLORS['dark'], linewidth=1.5
    )
    ax.add_patch(arr1)

    # Center -> Left (below)
    arr2 = FancyArrowPatch(
        (ctr_x - box_w / 2 - 0.15, ctr_y - 0.15),
        (left_cx + 1.4, ctr_y - 0.15),
        arrowstyle=arrow_style, color=COLORS['dark'], linewidth=1.5
    )
    ax.add_patch(arr2)

    # Center -> Right
    arr3 = FancyArrowPatch(
        (ctr_x + box_w / 2 + 0.15, ctr_y + 0.15),
        (right_cx - 1.4, ctr_y + 0.15),
        arrowstyle=arrow_style, color=COLORS['dark'], linewidth=1.5
    )
    ax.add_patch(arr3)

    # Right -> Center (below)
    arr4 = FancyArrowPatch(
        (right_cx - 1.4, ctr_y - 0.15),
        (ctr_x + box_w / 2 + 0.15, ctr_y - 0.15),
        arrowstyle=arrow_style, color=COLORS['dark'], linewidth=1.5
    )
    ax.add_patch(arr4)

    path = os.path.join(OUTPUT_DIR, 'ch14-bayesian-opt-concept.png')
    fig.savefig(path, bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    print(f'  Created: {path}')


# ---------------------------------------------------------------------------
# Diagram 7: PCA Overview
# ---------------------------------------------------------------------------
def draw_pca_overview():
    setup_style()
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5)
    ax.axis('off')

    # Title
    ax.text(6.5, 4.6, 'Principal Component Analysis',
            ha='center', va='center', fontsize=18, fontweight='bold',
            color=COLORS['dark'])

    # --- LEFT: Original matrix (n x p = 4 rows x 5 cols) ---
    lm_x, lm_y = 1.0, 1.0
    lm_w, lm_h = 3.5, 2.8
    cell_w_left = lm_w / 5
    cell_h = lm_h / 4

    # Background rectangle
    left_bg = FancyBboxPatch(
        (lm_x, lm_y), lm_w, lm_h,
        boxstyle="round,pad=0.08",
        facecolor=COLORS['light_green'], edgecolor=ayu_dark.AYU_GREEN, linewidth=2
    )
    ax.add_patch(left_bg)

    # Inner grid cells
    pad = 0.06
    for row in range(4):
        for col in range(5):
            cx = lm_x + col * cell_w_left + pad
            cy = lm_y + (3 - row) * cell_h + pad
            cw = cell_w_left - 2 * pad
            ch = cell_h - 2 * pad
            cell = FancyBboxPatch(
                (cx, cy), cw, ch,
                boxstyle="round,pad=0.02",
                facecolor=ayu_dark.AYU_GREEN, edgecolor=COLORS['light_green'],
                linewidth=0.5
            )
            ax.add_patch(cell)

    # Labels
    ax.text(lm_x + lm_w / 2, lm_y + lm_h + 0.25, 'X',
            ha='center', va='bottom', fontsize=16, fontweight='bold',
            color=COLORS['dark'])
    ax.text(lm_x + lm_w / 2, lm_y - 0.2, 'n \u00d7 p  (correlated)',
            ha='center', va='top', fontsize=11, color=COLORS['gray'])

    # --- CENTER: Big arrow ---
    arrow_x0 = lm_x + lm_w + 0.5
    arrow_x1 = 8.5
    arrow_cy = lm_y + lm_h / 2

    # Thick arrow body
    arrow_body_h = 0.4
    arrow_head_w = 0.5
    arrow_head_h = 0.8

    arrow_pts = [
        (arrow_x0, arrow_cy - arrow_body_h / 2),
        (arrow_x1 - arrow_head_w, arrow_cy - arrow_body_h / 2),
        (arrow_x1 - arrow_head_w, arrow_cy - arrow_head_h / 2),
        (arrow_x1, arrow_cy),
        (arrow_x1 - arrow_head_w, arrow_cy + arrow_head_h / 2),
        (arrow_x1 - arrow_head_w, arrow_cy + arrow_body_h / 2),
        (arrow_x0, arrow_cy + arrow_body_h / 2),
    ]
    arrow_poly = plt.Polygon(arrow_pts, closed=True,
                             facecolor=COLORS['teal'], edgecolor='none')
    ax.add_patch(arrow_poly)

    # Text above and below arrow
    mid_arrow = (arrow_x0 + arrow_x1) / 2
    ax.text(mid_arrow, arrow_cy + 0.65, 'PCA',
            ha='center', va='bottom', fontsize=15, fontweight='bold',
            color=COLORS['teal'])
    ax.text(mid_arrow, arrow_cy - 0.65, 'Transform',
            ha='center', va='top', fontsize=12, color=COLORS['teal'])

    # --- RIGHT: Reduced matrix (n x k = 4 rows x 3 cols) ---
    rm_x = arrow_x1 + 0.5
    rm_w = 2.1  # narrower than left
    rm_h = lm_h
    cell_w_right = rm_w / 3

    right_bg = FancyBboxPatch(
        (rm_x, lm_y), rm_w, rm_h,
        boxstyle="round,pad=0.08",
        facecolor=COLORS['light_blue'], edgecolor=ayu_dark.AYU_BLUE, linewidth=2
    )
    ax.add_patch(right_bg)

    for row in range(4):
        for col in range(3):
            cx = rm_x + col * cell_w_right + pad
            cy = lm_y + (3 - row) * cell_h + pad
            cw = cell_w_right - 2 * pad
            ch = cell_h - 2 * pad
            cell = FancyBboxPatch(
                (cx, cy), cw, ch,
                boxstyle="round,pad=0.02",
                facecolor='#4FC3F7', edgecolor=COLORS['light_blue'],
                linewidth=0.5
            )
            ax.add_patch(cell)

    # Labels
    ax.text(rm_x + rm_w / 2, lm_y + rm_h + 0.25, 'X_reduced',
            ha='center', va='bottom', fontsize=16, fontweight='bold',
            color=COLORS['dark'])
    ax.text(rm_x + rm_w / 2, lm_y - 0.2, 'n \u00d7 k  (orthogonal)',
            ha='center', va='top', fontsize=11, color=COLORS['gray'])

    # --- BELOW center: explanatory text ---
    ax.text(6.5, 0.3, 'Variance preserved, dimensions reduced',
            ha='center', va='center', fontsize=12, fontstyle='italic',
            color=COLORS['gray'])

    path = os.path.join(OUTPUT_DIR, 'ch16-pca-overview.png')
    fig.savefig(path, bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    print(f'  Created: {path}')


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    print('Generating concept diagrams 5-7...')
    draw_conformal_prediction()
    draw_bayesian_opt()
    draw_pca_overview()
    print('Done.')
