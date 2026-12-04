"""
Generate concept diagrams 8-9 for the textbook.

Diagram 8: Exploration vs Exploitation in Bayesian Optimization (Ch14)
Diagram 9: Curse of Dimensionality (Ch16)
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[2] / "textbook" / "ddods_styling_guide" / "graphics"))
import ayu_dark  # noqa: E402  DDODS ayu night-owl theme (shared with textbook/scripts)
ayu_dark.apply()

COLORS = dict(ayu_dark.COLORS)  # ayu night-owl palette

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets" / "images" / "concepts"

SAVEFIG_KWARGS = dict(dpi=150, bbox_inches='tight', pad_inches=0.3,
                      facecolor=ayu_dark.AYU_BG)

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


# ─────────────────────────────────────────────────────────────────────────────
# Diagram 8: Exploration vs Exploitation in Bayesian Optimization
# ─────────────────────────────────────────────────────────────────────────────
def make_diagram_8():
    setup_style()
    rng = np.random.default_rng(42)

    x_dense = np.linspace(0, 10, 200)
    # True function (unknown to optimizer)
    y_true = np.sin(x_dense) + 0.5 * np.sin(3 * x_dense)

    # Evaluated points (5 points the optimizer has tried)
    x_eval = np.array([1.0, 3.0, 4.5, 7.0, 9.0])
    y_eval = np.sin(x_eval) + 0.5 * np.sin(3 * x_eval) + rng.normal(0, 0.1, 5)

    # Surrogate mean: smooth interpolation through evaluated points
    # Use the true function as the surrogate mean (in practice, fitted GP)
    y_mean = y_true.copy()

    # Confidence band width: wider far from evaluated points, narrow near them
    # Compute distance from each x_dense point to nearest evaluated point
    dist_to_nearest = np.min(
        np.abs(x_dense[:, None] - x_eval[None, :]), axis=1
    )
    # Normalize and scale to get sigma (narrow near points, wide far away)
    sigma = 0.15 + 0.55 * (dist_to_nearest / dist_to_nearest.max())
    # Smooth the sigma a bit for visual appeal
    from scipy.ndimage import gaussian_filter1d
    sigma = gaussian_filter1d(sigma, sigma=5)

    y_upper = y_mean + sigma
    y_lower = y_mean - sigma

    # --- Plot ---
    fig, ax = plt.subplots(figsize=(10, 5))

    # Confidence band
    ax.fill_between(
        x_dense, y_lower, y_upper,
        alpha=0.2, color=COLORS['teal'], label='Confidence band'
    )
    # Surrogate mean
    ax.plot(
        x_dense, y_mean,
        color=COLORS['teal'], linewidth=2.2, label='Surrogate mean'
    )
    # Evaluated points
    ax.scatter(
        x_eval, y_eval,
        color=COLORS['dark'], s=80, zorder=5, label='Evaluated points',
        edgecolors='white', linewidths=1.2
    )

    # --- Exploit annotation ---
    # Near x~4.5 the surrogate is near minimum and band is narrow
    exploit_x = 4.5
    exploit_y = np.sin(exploit_x) + 0.5 * np.sin(3 * exploit_x)
    ax.annotate(
        'Exploit\n(refine best)',
        xy=(exploit_x, exploit_y - 0.15),
        xytext=(exploit_x + 0.6, exploit_y - 1.1),
        fontsize=11, fontweight='bold', color=COLORS['green'],
        ha='center',
        arrowprops=dict(
            arrowstyle='->', color=COLORS['green'],
            lw=2.2, connectionstyle='arc3,rad=-0.15'
        ),
    )

    # --- Explore annotation ---
    # Around x~6 the band is widest (far from evaluated points)
    explore_x = 5.9
    explore_y_mean = np.sin(explore_x) + 0.5 * np.sin(3 * explore_x)
    # Point to the upper edge of the band to emphasize uncertainty
    idx_explore = np.argmin(np.abs(x_dense - explore_x))
    explore_y_upper = y_upper[idx_explore]
    ax.annotate(
        'Explore\n(reduce uncertainty)',
        xy=(explore_x, explore_y_upper + 0.05),
        xytext=(explore_x + 1.4, explore_y_upper + 0.85),
        fontsize=11, fontweight='bold', color=COLORS['coral'],
        ha='center',
        arrowprops=dict(
            arrowstyle='->', color=COLORS['coral'],
            lw=2.2, connectionstyle='arc3,rad=0.15'
        ),
    )

    ax.set_xlabel('Hyperparameter Value', fontsize=12)
    ax.set_ylabel('Objective Function', fontsize=12)
    ax.set_title(
        'Exploration vs Exploitation in Bayesian Optimization',
        fontsize=14, fontweight='bold', pad=12
    )
    ax.legend(loc='upper right', framealpha=0.9, fontsize=10)

    out = OUTPUT_DIR / 'ch14-exploration-exploitation.png'
    fig.savefig(out, **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f"Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Diagram 9: Curse of Dimensionality
# ─────────────────────────────────────────────────────────────────────────────
def make_diagram_9():
    setup_style()
    rng = np.random.default_rng(42)

    fig = plt.figure(figsize=(14, 4.5))
    fig.suptitle(
        'The Curse of Dimensionality',
        fontsize=15, fontweight='bold', y=1.02
    )

    # ── Left panel: 2D ──────────────────────────────────────────────────────
    ax1 = fig.add_subplot(1, 3, 1)
    pts_2d = rng.uniform(0, 1, size=(30, 2))

    # Draw unit square boundary
    square = plt.Rectangle(
        (0, 0), 1, 1, fill=False, edgecolor=COLORS['dark'],
        linewidth=1.5, linestyle='--'
    )
    ax1.add_patch(square)

    ax1.scatter(
        pts_2d[:, 0], pts_2d[:, 1],
        color=COLORS['teal'], s=50, zorder=5,
        edgecolors='white', linewidths=0.8
    )
    ax1.set_xlim(-0.12, 1.12)
    ax1.set_ylim(-0.12, 1.12)
    ax1.set_aspect('equal')
    ax1.set_title('2 Dimensions\n(30 points, dense)', fontsize=12, pad=8)
    ax1.set_xlabel('$x_1$')
    ax1.set_ylabel('$x_2$')

    # ── Center panel: 3D ────────────────────────────────────────────────────
    ax2 = fig.add_subplot(1, 3, 2, projection='3d')
    pts_3d = rng.uniform(0, 1, size=(30, 3))

    # Draw wireframe cube edges
    cube_edges = [
        # bottom face
        ([0, 1], [0, 0], [0, 0]), ([1, 1], [0, 1], [0, 0]),
        ([1, 0], [1, 1], [0, 0]), ([0, 0], [1, 0], [0, 0]),
        # top face
        ([0, 1], [0, 0], [1, 1]), ([1, 1], [0, 1], [1, 1]),
        ([1, 0], [1, 1], [1, 1]), ([0, 0], [1, 0], [1, 1]),
        # vertical edges
        ([0, 0], [0, 0], [0, 1]), ([1, 1], [0, 0], [0, 1]),
        ([1, 1], [1, 1], [0, 1]), ([0, 0], [1, 1], [0, 1]),
    ]
    for xs, ys, zs in cube_edges:
        ax2.plot(xs, ys, zs, color=COLORS['dark'], linewidth=1.0,
                 linestyle='--', alpha=0.6)

    ax2.scatter(
        pts_3d[:, 0], pts_3d[:, 1], pts_3d[:, 2],
        color=COLORS['blue'], s=50, zorder=5,
        edgecolors='white', linewidths=0.8, depthshade=True
    )
    ax2.view_init(elev=20, azim=45)
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.set_zlim(0, 1)
    ax2.set_xlabel('$x_1$', fontsize=9, labelpad=2)
    ax2.set_ylabel('$x_2$', fontsize=9, labelpad=2)
    ax2.set_zlabel('$x_3$', fontsize=9, labelpad=2)
    ax2.set_title('3 Dimensions\n(30 points, sparse)', fontsize=12, pad=8)
    ax2.tick_params(axis='both', labelsize=8)
    # Lighten the 3D pane backgrounds
    ax2.xaxis.pane.fill = False
    ax2.yaxis.pane.fill = False
    ax2.zaxis.pane.fill = False
    ax2.xaxis.pane.set_edgecolor('lightgray')
    ax2.yaxis.pane.set_edgecolor('lightgray')
    ax2.zaxis.pane.set_edgecolor('lightgray')

    # ── Right panel: high-D concept ─────────────────────────────────────────
    ax3 = fig.add_subplot(1, 3, 3)
    ax3.set_aspect('equal')
    ax3.set_xlim(-1.6, 1.6)
    ax3.set_ylim(-1.6, 1.6)
    ax3.axis('off')
    ax3.set_title('$d \\gg 3$ Dimensions\n(points cluster at boundary)',
                  fontsize=12, pad=8)

    # Draw the hypersphere boundary
    theta_circle = np.linspace(0, 2 * np.pi, 200)
    r_circle = 1.15
    ax3.plot(
        r_circle * np.cos(theta_circle),
        r_circle * np.sin(theta_circle),
        color=COLORS['dark'], linewidth=2.0
    )

    # Place ~20 points clustered near the boundary
    n_boundary = 20
    angles = rng.uniform(0, 2 * np.pi, n_boundary)
    # Radii concentrated near the boundary (between 0.85 and 1.1)
    radii = 0.85 + 0.25 * rng.uniform(0, 1, n_boundary)
    bx = radii * np.cos(angles)
    by = radii * np.sin(angles)
    ax3.scatter(
        bx, by, color=COLORS['purple'], s=50, zorder=5,
        edgecolors='white', linewidths=0.8
    )

    # Draw small arrows pointing outward from center toward edge
    n_arrows = 8
    arrow_angles = np.linspace(0, 2 * np.pi, n_arrows, endpoint=False)
    for a in arrow_angles:
        ax3.annotate(
            '', xy=(0.78 * np.cos(a), 0.78 * np.sin(a)),
            xytext=(0.25 * np.cos(a), 0.25 * np.sin(a)),
            arrowprops=dict(
                arrowstyle='->', color=COLORS['gray'],
                lw=1.3, alpha=0.6
            ),
        )

    # Text annotation
    ax3.text(
        0, -1.42,
        'Volume concentrates\nat the surface',
        ha='center', va='top', fontsize=10, fontstyle='italic',
        color=COLORS['dark']
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out = OUTPUT_DIR / 'ch16-curse-of-dimensionality.png'
    fig.savefig(out, **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f"Saved: {out}")


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    make_diagram_8()
    make_diagram_9()
    print("\nAll diagrams generated successfully.")
