"""Generate concept diagrams for Ch1, Ch2, Ch3, and Appendix."""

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
SAVEFIG_KWARGS = {'dpi': 150, 'bbox_inches': 'tight', 'pad_inches': 0.3, 'facecolor': ayu_dark.AYU_BG}

OUT_DIR = 'docs/assets/images/concepts'
os.makedirs(OUT_DIR, exist_ok=True)


def add_box(ax, x, y, w, h, text, color, text_color='white', fontsize=10, alpha=1.0):
    """Add a rounded rectangle with centered text."""
    box = FancyBboxPatch(
        (x - w/2, y - h/2), w, h,
        boxstyle="round,pad=0.1",
        facecolor=ayu_dark.fill(color), edgecolor='none', alpha=alpha,
        transform=ax.transData, zorder=2
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize,
            fontweight='bold', color=text_color, zorder=3)
    return box


def add_arrow(ax, x1, y1, x2, y2, color=COLORS['dark'], style='->', lw=1.5):
    """Add an arrow between two points."""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=15,
        color=color, lw=lw, zorder=1
    )
    ax.add_patch(arrow)
    return arrow


# ============================================================
# CHAPTER 1 DIAGRAMS
# ============================================================

def ch01_ecosystem_architecture():
    """Layered package architecture showing 8 core + 9 extension packages."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title('py-tidymodels Ecosystem Architecture', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # Core pipeline layers (bottom to top)
    layers = [
        ('Layer 1: py-hardhat', 'Data Preprocessing', COLORS['teal']),
        ('Layer 2: py-parsnip', '40 Models, 43 Engines', COLORS['blue']),
        ('Layer 3: py-rsample', 'Splitting & Resampling', COLORS['green']),
        ('Layer 4: py-workflows', 'Pipeline Composition', COLORS['purple']),
        ('Layer 5: py-recipes', '120 Feature Steps', COLORS['coral']),
        ('Layer 6: py-yardstick', '25 Metrics', COLORS['amber']),
        ('Layer 7: py-tune', '7 Tuning Methods', '#E74C3C'),
        ('Layer 8: py-workflowsets', 'Multi-Model Comparison', COLORS['dark']),
    ]

    box_w = 5.5
    box_h = 0.6
    start_y = 0.8
    spacing = 0.78

    # Draw core layers
    for i, (name, desc, color) in enumerate(layers):
        y = start_y + i * spacing
        box = FancyBboxPatch(
            (0.8, y - box_h/2), box_w, box_h,
            boxstyle="round,pad=0.08",
            facecolor=ayu_dark.fill(color), edgecolor='none', alpha=0.9
        )
        ax.add_patch(box)
        ax.text(0.8 + box_w/2, y, f'{name}  |  {desc}',
                ha='center', va='center', fontsize=9, fontweight='bold', color='white')

        # Arrow between layers
        if i > 0:
            add_arrow(ax, 0.8 + box_w/2, y - box_h/2 - 0.05,
                     0.8 + box_w/2, y - spacing + box_h/2 + 0.05,
                     color=COLORS['gray'], lw=1.0)

    # Extension packages on the right
    extensions = [
        'py-bayes', 'py-interpret', 'py-backtest',
        'py-mlflow', 'py-visualize', 'py-stacks',
        'py-story', 'py-reconcile', 'py-causal',
    ]

    ax.text(8.5, 7.2, 'Extensions', ha='center', va='center',
            fontsize=11, fontweight='bold', color=COLORS['dark'])

    for i, name in enumerate(extensions):
        y = 6.5 - i * 0.6
        box = FancyBboxPatch(
            (7.0, y - 0.22), 3.0, 0.44,
            boxstyle="round,pad=0.06",
            facecolor=COLORS['light_blue'], edgecolor=COLORS['blue'], alpha=0.7, lw=0.8
        )
        ax.add_patch(box)
        ax.text(8.5, y, name, ha='center', va='center', fontsize=8,
                fontweight='bold', color=COLORS['dark'])

    # Bracket connecting extensions to core
    ax.annotate('', xy=(6.8, 3.5), xytext=(6.8, 6.5),
                arrowprops=dict(arrowstyle='-', color=COLORS['gray'], lw=1.5,
                               connectionstyle='arc3,rad=0'))
    add_arrow(ax, 6.8, 5.0, 6.4, 5.0, color=COLORS['gray'], lw=1.5)

    # Label
    ax.text(5.0, 7.5, 'CORE PIPELINE', ha='center', fontsize=11,
            fontweight='bold', color=COLORS['dark'], style='italic')

    fig.savefig(f'{OUT_DIR}/ch01-ecosystem-architecture.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch01-ecosystem-architecture.png')


def ch01_three_model_types():
    """Three model types: descriptive, inferential, predictive."""
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle('Three Types of Models', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], y=1.02)

    rng = np.random.default_rng(42)

    # --- Descriptive ---
    ax = axes[0]
    x = np.linspace(0, 10, 50)
    y = 2 * np.sin(x) + rng.normal(0, 0.5, 50)
    ax.scatter(x, y, color=COLORS['teal'], alpha=0.5, s=20)
    # Smoother
    from numpy.polynomial import polynomial as P
    coeffs = np.polyfit(x, y, 8)
    y_smooth = np.polyval(coeffs, x)
    ax.plot(x, y_smooth, color=COLORS['coral'], lw=2.5)
    ax.set_title('Descriptive', fontsize=12, fontweight='bold', color=COLORS['teal'])
    ax.text(5, -3.0, 'Summarize & visualize\npatterns in data',
            ha='center', fontsize=9, color=COLORS['dark'], style='italic')
    ax.set_xlabel('x', fontsize=9)
    ax.set_ylabel('y', fontsize=9)

    # --- Inferential ---
    ax = axes[1]
    x = rng.uniform(0, 10, 40)
    y = 1.5 * x + rng.normal(0, 2, 40) + 3
    ax.scatter(x, y, color=COLORS['teal'], alpha=0.5, s=20)
    # Regression line with CI band
    m, b = np.polyfit(x, y, 1)
    x_fit = np.linspace(0, 10, 100)
    y_fit = m * x_fit + b
    ax.plot(x_fit, y_fit, color=COLORS['blue'], lw=2.5)
    ax.fill_between(x_fit, y_fit - 2.5, y_fit + 2.5, color=COLORS['blue'], alpha=0.15)
    ax.set_title('Inferential', fontsize=12, fontweight='bold', color=COLORS['blue'])
    ax.text(5, -1.5, 'Test hypotheses &\nquantify relationships',
            ha='center', fontsize=9, color=COLORS['dark'], style='italic')
    # Add p-value annotation
    ax.annotate(f'slope = {m:.2f}\np < 0.001', xy=(1.5, 15),
                fontsize=8, color=COLORS['blue'],
                bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['light_blue'], alpha=0.8))
    ax.set_xlabel('x', fontsize=9)
    ax.set_ylabel('y', fontsize=9)

    # --- Predictive ---
    ax = axes[2]
    x_train = rng.uniform(0, 8, 30)
    y_train = np.sin(x_train) * 3 + rng.normal(0, 0.8, 30) + 5
    x_test = np.array([8.5, 9.0, 9.5, 10.0])
    y_test_pred = np.sin(x_test) * 3 + 5
    ax.scatter(x_train, y_train, color=COLORS['teal'], alpha=0.5, s=20, label='Train')
    ax.scatter(x_test, y_test_pred, color=COLORS['coral'], s=60, marker='*',
               zorder=5, label='Predictions')
    # Complex fitted curve
    x_all = np.linspace(0, 10, 200)
    coeffs = np.polyfit(x_train, y_train, 6)
    y_all = np.polyval(coeffs, x_all)
    ax.plot(x_all, y_all, color=COLORS['purple'], lw=2, alpha=0.7)
    ax.axvline(8.2, color=COLORS['gray'], ls='--', alpha=0.5, lw=1)
    ax.text(8.4, 2.5, 'Test', fontsize=8, color=COLORS['gray'])
    ax.text(7.8, 2.5, 'Train', fontsize=8, color=COLORS['gray'], ha='right')
    ax.set_title('Predictive', fontsize=12, fontweight='bold', color=COLORS['purple'])
    ax.text(5, 1.0, 'Optimize accuracy\non unseen data',
            ha='center', fontsize=9, color=COLORS['dark'], style='italic')
    ax.set_xlabel('x', fontsize=9)
    ax.set_ylabel('y', fontsize=9)

    for a in axes:
        a.spines['top'].set_visible(False)
        a.spines['right'].set_visible(False)

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/ch01-three-model-types.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch01-three-model-types.png')


def ch01_engine_abstraction():
    """One ModelSpec -> multiple engine backends."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('The Engine Abstraction', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # Central ModelSpec box
    spec_box = FancyBboxPatch(
        (3.0, 3.5), 4.0, 1.2,
        boxstyle="round,pad=0.15",
        facecolor=COLORS['teal'], edgecolor='none'
    )
    ax.add_patch(spec_box)
    ax.text(5.0, 4.1, 'boost_tree(trees=500, tree_depth=6)', ha='center', va='center',
            fontsize=10, fontweight='bold', color='white')
    ax.text(5.0, 3.7, 'ModelSpec: What you want', ha='center', va='center',
            fontsize=8, color=COLORS['light_teal'], style='italic')

    # Engine boxes
    engines = [
        (1.5, 1.3, 'XGBoost\nengine="xgboost"', COLORS['blue']),
        (5.0, 1.3, 'LightGBM\nengine="lightgbm"', COLORS['green']),
        (8.5, 1.3, 'CatBoost\nengine="catboost"', COLORS['purple']),
    ]

    for ex, ey, label, color in engines:
        box = FancyBboxPatch(
            (ex - 1.3, ey - 0.5), 2.6, 1.0,
            boxstyle="round,pad=0.1",
            facecolor=ayu_dark.fill(color), edgecolor='none', alpha=0.85
        )
        ax.add_patch(box)
        ax.text(ex, ey, label, ha='center', va='center',
                fontsize=9, fontweight='bold', color='white')
        # Arrow from spec to engine
        add_arrow(ax, 5.0, 3.5, ex, 1.85, color=COLORS['dark'], lw=1.5)

    # "Same interface" label
    ax.text(5.0, 5.4, 'One specification, swap engine with one word',
            ha='center', va='center', fontsize=10, color=COLORS['dark'], style='italic')

    # Output consistency note
    ax.text(5.0, 0.3, 'All produce identical output: fit() / predict() / extract_outputs()',
            ha='center', va='center', fontsize=9, color=COLORS['gray'])

    fig.savefig(f'{OUT_DIR}/ch01-engine-abstraction.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch01-engine-abstraction.png')


def ch01_pit_of_success():
    """Pit of success: easiest path = correct path."""
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('The Pit of Success Philosophy', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # Left side: common pitfalls
    ax.text(2.5, 5.3, 'Common Pitfalls', ha='center', fontsize=11,
            fontweight='bold', color=COLORS['coral'])

    pitfalls = [
        'Data leakage in\npreprocessing',
        'Column mismatch\ntrain vs test',
        'Accidental mutation\nof model config',
        'Inconsistent output\nformats',
    ]
    for i, text in enumerate(pitfalls):
        y = 4.4 - i * 1.1
        box = FancyBboxPatch(
            (0.5, y - 0.4), 4.0, 0.8,
            boxstyle="round,pad=0.08",
            facecolor=COLORS['light_red'], edgecolor=COLORS['coral'], lw=1.0, alpha=0.8
        )
        ax.add_patch(box)
        ax.text(2.5, y, text, ha='center', va='center', fontsize=8, color=COLORS['dark'])

    # Arrow
    add_arrow(ax, 4.8, 3.0, 5.2, 3.0, color=COLORS['dark'], lw=2)

    # Right side: py-tidymodels solutions
    ax.text(7.5, 5.3, 'py-tidymodels Solution', ha='center', fontsize=11,
            fontweight='bold', color=COLORS['green'])

    solutions = [
        'Workflow binds\nprep to fit()',
        'Blueprint enforces\ncolumn alignment',
        'Frozen dataclasses\n+ MappingProxyType',
        'Three-DataFrame\noutput pattern',
    ]
    for i, text in enumerate(solutions):
        y = 4.4 - i * 1.1
        box = FancyBboxPatch(
            (5.5, y - 0.4), 4.0, 0.8,
            boxstyle="round,pad=0.08",
            facecolor=COLORS['light_green'], edgecolor=COLORS['green'], lw=1.0, alpha=0.8
        )
        ax.add_patch(box)
        ax.text(7.5, y, text, ha='center', va='center', fontsize=8, color=COLORS['dark'])

    fig.savefig(f'{OUT_DIR}/ch01-pit-of-success.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch01-pit-of-success.png')


# ============================================================
# CHAPTER 2 DIAGRAMS
# ============================================================

def ch02_method_chaining():
    """Method chaining flow: data -> filter -> assign -> sort -> select."""
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 4.5)
    ax.axis('off')
    ax.set_title('Method Chaining: Readable Data Pipelines', fontsize=14,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    steps = [
        ('DataFrame', '.query()', '.assign()', '.sort_values()', '[cols]'),
    ]

    labels = [
        ('ames', COLORS['dark']),
        ('.query("price > 0")', COLORS['teal']),
        ('.assign(log_price=...)', COLORS['blue']),
        ('.sort_values("log_price")', COLORS['purple']),
        ('[["log_price", ...]]', COLORS['green']),
    ]

    x_positions = [1.0, 3.2, 5.4, 7.6, 9.8]

    # Sub-labels showing what happens
    sub_labels = [
        '2930 rows', 'Filter rows', 'Add column', 'Reorder', 'Select cols'
    ]

    for i, ((label, color), x) in enumerate(zip(labels, x_positions)):
        box = FancyBboxPatch(
            (x - 0.9, 1.8), 1.8, 1.2,
            boxstyle="round,pad=0.1",
            facecolor=ayu_dark.fill(color), edgecolor='none', alpha=0.85
        )
        ax.add_patch(box)
        ax.text(x, 2.4, label, ha='center', va='center', fontsize=8,
                fontweight='bold', color='white', wrap=True)

        ax.text(x, 1.2, sub_labels[i], ha='center', va='center', fontsize=8,
                color=COLORS['gray'], style='italic')

        if i < len(labels) - 1:
            add_arrow(ax, x + 0.95, 2.4, x_positions[i+1] - 0.95, 2.4,
                     color=COLORS['dark'], lw=1.5)

    # Top annotation
    ax.text(5.5, 3.8, 'Each method returns a DataFrame, enabling fluent chaining',
            ha='center', fontsize=10, color=COLORS['dark'], style='italic')

    # R comparison note
    ax.text(5.5, 0.5, 'Analogous to R\'s dplyr: filter() |> mutate() |> arrange() |> select()',
            ha='center', fontsize=8, color=COLORS['gray'])

    fig.savefig(f'{OUT_DIR}/ch02-method-chaining.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch02-method-chaining.png')


def ch02_reshape_wide_long():
    """Wide <-> Long format with melt and pivot."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('Reshaping: Wide vs Long Format', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # Wide format table
    ax.text(2.5, 5.3, 'Wide Format', ha='center', fontsize=11, fontweight='bold',
            color=COLORS['teal'])

    wide_data = [
        ['model', 'rmse', 'mae'],
        ['linear', '25000', '18000'],
        ['forest', '22000', '16000'],
        ['boost', '21000', '15500'],
    ]

    table_x, table_y = 0.5, 3.0
    cell_w, cell_h = 1.3, 0.45

    for r, row in enumerate(wide_data):
        for c, val in enumerate(row):
            color = COLORS['teal'] if r == 0 else COLORS['light_teal']
            text_color = 'white' if r == 0 else COLORS['dark']
            box = FancyBboxPatch(
                (table_x + c * cell_w, table_y + (3 - r) * cell_h),
                cell_w - 0.05, cell_h - 0.05,
                boxstyle="round,pad=0.02",
                facecolor=ayu_dark.fill(color), edgecolor=COLORS['teal'], lw=0.5
            )
            ax.add_patch(box)
            ax.text(table_x + c * cell_w + cell_w/2 - 0.025,
                    table_y + (3 - r) * cell_h + cell_h/2 - 0.025,
                    val, ha='center', va='center', fontsize=8,
                    fontweight='bold' if r == 0 else 'normal', color=text_color)

    # Arrows
    ax.annotate('', xy=(6.5, 4.3), xytext=(4.5, 4.3),
                arrowprops=dict(arrowstyle='->', color=COLORS['blue'], lw=2))
    ax.text(5.5, 4.55, 'melt()', ha='center', fontsize=10, fontweight='bold',
            color=COLORS['blue'])

    ax.annotate('', xy=(4.5, 3.0), xytext=(6.5, 3.0),
                arrowprops=dict(arrowstyle='->', color=COLORS['purple'], lw=2))
    ax.text(5.5, 2.75, 'pivot()', ha='center', fontsize=10, fontweight='bold',
            color=COLORS['purple'])

    # Long format table
    ax.text(8.0, 5.3, 'Long Format', ha='center', fontsize=11, fontweight='bold',
            color=COLORS['purple'])

    long_data = [
        ['model', 'metric', 'value'],
        ['linear', 'rmse', '25000'],
        ['forest', 'rmse', '22000'],
        ['boost', 'rmse', '21000'],
        ['linear', 'mae', '18000'],
        ['forest', 'mae', '16000'],
        ['boost', 'mae', '15500'],
    ]

    table_x2 = 6.5
    cell_w2 = 1.15

    for r, row in enumerate(long_data):
        for c, val in enumerate(row):
            color = COLORS['purple'] if r == 0 else COLORS['light_purple']
            text_color = 'white' if r == 0 else COLORS['dark']
            box = FancyBboxPatch(
                (table_x2 + c * cell_w2, table_y + (6 - r) * (cell_h * 0.7)),
                cell_w2 - 0.05, cell_h * 0.7 - 0.03,
                boxstyle="round,pad=0.02",
                facecolor=ayu_dark.fill(color), edgecolor=COLORS['purple'], lw=0.5
            )
            ax.add_patch(box)
            ax.text(table_x2 + c * cell_w2 + cell_w2/2 - 0.025,
                    table_y + (6 - r) * (cell_h * 0.7) + cell_h * 0.35 - 0.015,
                    val, ha='center', va='center', fontsize=7,
                    fontweight='bold' if r == 0 else 'normal', color=text_color)

    # Bottom note
    ax.text(5.0, 0.6, 'Long format is better for plotting; wide format is better for tables',
            ha='center', fontsize=9, color=COLORS['gray'], style='italic')

    fig.savefig(f'{OUT_DIR}/ch02-reshape-wide-long.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch02-reshape-wide-long.png')


def ch02_groupby_split_apply_combine():
    """GroupBy split-apply-combine pattern."""
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.5)
    ax.axis('off')
    ax.set_title('GroupBy: Split-Apply-Combine', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # Original DataFrame
    add_box(ax, 1.5, 3.5, 2.2, 1.8, '', COLORS['off_white'], alpha=0)
    box_bg = FancyBboxPatch(
        (0.4, 2.4), 2.2, 2.2,
        boxstyle="round,pad=0.1",
        facecolor=COLORS['off_white'], edgecolor=COLORS['dark'], lw=1.0
    )
    ax.add_patch(box_bg)
    ax.text(1.5, 4.3, 'DataFrame', ha='center', fontsize=10, fontweight='bold',
            color=COLORS['dark'])
    # Mini rows with colors
    group_colors = {'A': COLORS['teal'], 'B': COLORS['blue'], 'C': COLORS['purple']}
    rows = [('A', '100'), ('B', '200'), ('A', '150'), ('C', '300'),
            ('B', '250'), ('C', '350')]
    for i, (g, v) in enumerate(rows):
        y_pos = 4.0 - i * 0.25
        ax.add_patch(FancyBboxPatch(
            (0.6, y_pos - 0.1), 0.6, 0.2,
            boxstyle="round,pad=0.02",
            facecolor=group_colors[g], edgecolor='none', alpha=0.6
        ))
        ax.text(0.9, y_pos, g, ha='center', va='center', fontsize=7, color='white', fontweight='bold')
        ax.text(1.8, y_pos, v, ha='center', va='center', fontsize=7, color=COLORS['dark'])

    # SPLIT arrow
    add_arrow(ax, 2.7, 3.5, 3.6, 3.5, color=COLORS['dark'], lw=2)
    ax.text(3.15, 3.85, 'SPLIT', ha='center', fontsize=9, fontweight='bold', color=COLORS['dark'])

    # Split groups
    groups = [
        ('Group A', COLORS['teal'], 4.6, [('A', '100'), ('A', '150')]),
        ('Group B', COLORS['blue'], 3.5, [('B', '200'), ('B', '250')]),
        ('Group C', COLORS['purple'], 2.4, [('C', '300'), ('C', '350')]),
    ]

    for label, color, y_center, data in groups:
        box = FancyBboxPatch(
            (3.7, y_center - 0.4), 1.6, 0.8,
            boxstyle="round,pad=0.06",
            facecolor=ayu_dark.fill(color), edgecolor='none', alpha=0.2
        )
        ax.add_patch(box)
        ax.text(4.5, y_center + 0.2, label, ha='center', va='center',
                fontsize=7, fontweight='bold', color=color)
        vals = ', '.join([v for _, v in data])
        ax.text(4.5, y_center - 0.1, vals, ha='center', va='center',
                fontsize=7, color=COLORS['dark'])

    # APPLY arrow
    add_arrow(ax, 5.4, 3.5, 6.3, 3.5, color=COLORS['dark'], lw=2)
    ax.text(5.85, 3.85, 'APPLY', ha='center', fontsize=9, fontweight='bold', color=COLORS['dark'])

    # Apply function boxes
    for label, color, y_center, _ in groups:
        box = FancyBboxPatch(
            (6.4, y_center - 0.35), 1.6, 0.7,
            boxstyle="round,pad=0.06",
            facecolor=ayu_dark.fill(color), edgecolor='none', alpha=0.3
        )
        ax.add_patch(box)
        ax.text(7.2, y_center + 0.1, 'mean()', ha='center', va='center',
                fontsize=7, color=COLORS['dark'])

    # COMBINE arrow
    add_arrow(ax, 8.1, 3.5, 9.0, 3.5, color=COLORS['dark'], lw=2)
    ax.text(8.55, 3.85, 'COMBINE', ha='center', fontsize=9, fontweight='bold', color=COLORS['dark'])

    # Result
    result_box = FancyBboxPatch(
        (9.1, 2.5), 1.6, 2.0,
        boxstyle="round,pad=0.1",
        facecolor=COLORS['off_white'], edgecolor=COLORS['dark'], lw=1.0
    )
    ax.add_patch(result_box)
    ax.text(9.9, 4.2, 'Result', ha='center', fontsize=10, fontweight='bold', color=COLORS['dark'])

    results = [('A', '125'), ('B', '225'), ('C', '325')]
    for i, (g, v) in enumerate(results):
        y_pos = 3.7 - i * 0.35
        ax.add_patch(FancyBboxPatch(
            (9.2, y_pos - 0.12), 0.5, 0.24,
            boxstyle="round,pad=0.02",
            facecolor=group_colors[g], edgecolor='none', alpha=0.6
        ))
        ax.text(9.45, y_pos, g, ha='center', va='center', fontsize=7, color='white', fontweight='bold')
        ax.text(10.2, y_pos, v, ha='center', va='center', fontsize=7, color=COLORS['dark'])

    # Bottom note
    ax.text(5.5, 1.2, 'df.groupby("group")["value"].mean()',
            ha='center', fontsize=10, fontweight='bold', color=COLORS['dark'],
            family='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['off_white'],
                      edgecolor=COLORS['gray'], lw=0.5))

    fig.savefig(f'{OUT_DIR}/ch02-groupby-split-apply-combine.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch02-groupby-split-apply-combine.png')


# ============================================================
# CHAPTER 3 DIAGRAMS
# ============================================================

def ch03_mold_forge_pipeline():
    """Mold/Forge pipeline: formula -> mold() -> Blueprint + MoldedData -> forge()."""
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('The Mold/Forge Preprocessing Pipeline', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # TRAINING PHASE
    ax.text(3.5, 5.5, 'TRAINING PHASE', ha='center', fontsize=11,
            fontweight='bold', color=COLORS['teal'])

    # Formula + Data inputs
    add_box(ax, 1.5, 4.2, 2.0, 0.8, 'Formula\n"price ~ area + hood"', COLORS['amber'], fontsize=8)
    add_box(ax, 1.5, 3.0, 2.0, 0.8, 'Training Data\n(DataFrame)', COLORS['teal'], fontsize=8)

    # mold() function
    add_box(ax, 4.0, 3.6, 1.4, 1.6, 'mold()', COLORS['dark'], fontsize=11)

    # Arrows to mold
    add_arrow(ax, 2.55, 4.2, 3.25, 3.9, color=COLORS['dark'])
    add_arrow(ax, 2.55, 3.0, 3.25, 3.4, color=COLORS['dark'])

    # MoldedData output
    add_box(ax, 6.5, 4.5, 2.2, 0.7, 'Predictors\n(model matrix)', COLORS['blue'], fontsize=8)
    add_box(ax, 6.5, 3.6, 2.2, 0.6, 'Outcomes\n(target column)', COLORS['green'], fontsize=8)
    add_box(ax, 6.5, 2.6, 2.2, 0.7, 'Blueprint\n(immutable record)', COLORS['coral'], fontsize=8)

    add_arrow(ax, 4.75, 4.0, 5.35, 4.5, color=COLORS['dark'])
    add_arrow(ax, 4.75, 3.6, 5.35, 3.6, color=COLORS['dark'])
    add_arrow(ax, 4.75, 3.2, 5.35, 2.6, color=COLORS['dark'])

    # PREDICTION PHASE
    ax.text(10.0, 5.5, 'PREDICTION PHASE', ha='center', fontsize=11,
            fontweight='bold', color=COLORS['purple'])

    # New data + Blueprint inputs
    add_box(ax, 9.0, 1.5, 2.0, 0.7, 'New Data\n(test DataFrame)', COLORS['purple'], fontsize=8)

    # forge() function
    add_box(ax, 10.5, 2.6, 1.4, 0.9, 'forge()', COLORS['dark'], fontsize=10)

    # Arrow from Blueprint to forge
    add_arrow(ax, 7.65, 2.6, 9.75, 2.6, color=COLORS['coral'], lw=2)
    # Arrow from new data to forge
    add_arrow(ax, 9.5, 1.9, 10.5, 2.1, color=COLORS['dark'])

    # Aligned output
    add_box(ax, 10.5, 1.2, 2.2, 0.7, 'Aligned Predictors\n(same columns)', COLORS['green'], fontsize=8)
    add_arrow(ax, 10.5, 2.1, 10.5, 1.6, color=COLORS['dark'])

    # Key insight annotation
    ax.text(6.0, 0.4, 'Blueprint ensures test columns match training exactly\n'
            '(handles unseen categorical levels, preserves column order)',
            ha='center', fontsize=9, color=COLORS['gray'], style='italic')

    fig.savefig(f'{OUT_DIR}/ch03-mold-forge-pipeline.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch03-mold-forge-pipeline.png')


def ch03_three_dataframe_output():
    """Three-DataFrame output pattern: outputs, coefficients, stats."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    fig.suptitle('The Three-DataFrame Output Pattern: extract_outputs()',
                 fontsize=14, fontweight='bold', color=COLORS['dark'], y=1.02)

    # --- DataFrame 1: Outputs ---
    ax = axes[0]
    ax.axis('off')
    ax.set_title('1. Outputs\n(observation-level)', fontsize=10, fontweight='bold',
                 color=COLORS['teal'], pad=10)

    cols = ['actuals', 'fitted', 'residuals', 'split']
    data = [
        ['215000', '212345', '2654', 'train'],
        ['105000', '108234', '-3234', 'train'],
        ['...', '...', '...', '...'],
        ['189900', 'NaN', 'NaN', 'test'],
    ]

    cell_w, cell_h = 0.9, 0.3
    start_x, start_y = 0.02, 0.72

    for c, col in enumerate(cols):
        ax.text(start_x + c * cell_w + cell_w/2, start_y + cell_h,
                col, ha='center', va='center', fontsize=7, fontweight='bold',
                color='white',
                bbox=dict(boxstyle='round,pad=0.15', facecolor=COLORS['teal']))

    for r, row in enumerate(data):
        for c, val in enumerate(row):
            bg = COLORS['light_teal'] if r % 2 == 0 else ayu_dark.AYU_PANEL
            ax.text(start_x + c * cell_w + cell_w/2, start_y - r * cell_h,
                    val, ha='center', va='center', fontsize=7, color=COLORS['dark'],
                    bbox=dict(boxstyle='round,pad=0.12', facecolor=bg, edgecolor=COLORS['teal'],
                              lw=0.3))

    ax.text(0.5, 0.05, 'One row per observation\n(train + test combined)',
            ha='center', va='center', fontsize=8, color=COLORS['gray'],
            style='italic', transform=ax.transAxes)

    # --- DataFrame 2: Coefficients ---
    ax = axes[1]
    ax.axis('off')
    ax.set_title('2. Coefficients\n(model parameters)', fontsize=10, fontweight='bold',
                 color=COLORS['blue'], pad=10)

    cols2 = ['variable', 'coef', 'std_err', 'p_value']
    data2 = [
        ['Intercept', '-29876', '5432', '0.000'],
        ['gr_liv_area', '110.6', '4.32', '0.000'],
        ['year_built', '548.2', '78.9', '0.000'],
    ]

    for c, col in enumerate(cols2):
        ax.text(start_x + c * cell_w + cell_w/2, start_y + cell_h,
                col, ha='center', va='center', fontsize=7, fontweight='bold',
                color='white',
                bbox=dict(boxstyle='round,pad=0.15', facecolor=COLORS['blue']))

    for r, row in enumerate(data2):
        for c, val in enumerate(row):
            bg = COLORS['light_blue'] if r % 2 == 0 else ayu_dark.AYU_PANEL
            ax.text(start_x + c * cell_w + cell_w/2, start_y - r * cell_h,
                    val, ha='center', va='center', fontsize=7, color=COLORS['dark'],
                    bbox=dict(boxstyle='round,pad=0.12', facecolor=bg, edgecolor=COLORS['blue'],
                              lw=0.3))

    ax.text(0.5, 0.05, 'One row per model parameter\n(+ std_error, CI, VIF)',
            ha='center', va='center', fontsize=8, color=COLORS['gray'],
            style='italic', transform=ax.transAxes)

    # --- DataFrame 3: Stats ---
    ax = axes[2]
    ax.axis('off')
    ax.set_title('3. Stats\n(model-level metrics)', fontsize=10, fontweight='bold',
                 color=COLORS['purple'], pad=10)

    cols3 = ['metric', 'value']
    data3 = [
        ['rmse', '23456.78'],
        ['mae', '17234.56'],
        ['r2', '0.82'],
        ['adj_r2', '0.81'],
    ]

    cell_w3 = 1.3
    start_x3 = 0.2

    for c, col in enumerate(cols3):
        ax.text(start_x3 + c * cell_w3 + cell_w3/2, start_y + cell_h,
                col, ha='center', va='center', fontsize=8, fontweight='bold',
                color='white',
                bbox=dict(boxstyle='round,pad=0.15', facecolor=COLORS['purple']))

    for r, row in enumerate(data3):
        for c, val in enumerate(row):
            bg = COLORS['light_purple'] if r % 2 == 0 else ayu_dark.AYU_PANEL
            ax.text(start_x3 + c * cell_w3 + cell_w3/2, start_y - r * cell_h,
                    val, ha='center', va='center', fontsize=8, color=COLORS['dark'],
                    bbox=dict(boxstyle='round,pad=0.12', facecolor=bg, edgecolor=COLORS['purple'],
                              lw=0.3))

    ax.text(0.5, 0.05, 'One row per summary metric\n(RMSE, MAE, R\u00b2, etc.)',
            ha='center', va='center', fontsize=8, color=COLORS['gray'],
            style='italic', transform=ax.transAxes)

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/ch03-three-dataframe-output.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch03-three-dataframe-output.png')


def ch03_dual_path_architecture():
    """Standard path vs Raw path for time series models."""
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('Dual-Path Architecture', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # Input on left
    add_box(ax, 1.2, 3.0, 1.8, 1.5, 'spec.fit(\n  data,\n  formula\n)', COLORS['dark'],
            fontsize=9)

    # Decision diamond
    diamond_x, diamond_y = 3.8, 3.0
    diamond = plt.Polygon(
        [(diamond_x, diamond_y + 0.7), (diamond_x + 1.0, diamond_y),
         (diamond_x, diamond_y - 0.7), (diamond_x - 1.0, diamond_y)],
        facecolor=COLORS['amber'], edgecolor='none'
    )
    ax.add_patch(diamond)
    ax.text(diamond_x, diamond_y, 'Engine\ntype?', ha='center', va='center',
            fontsize=8, fontweight='bold', color='white')

    add_arrow(ax, 2.15, 3.0, 2.75, 3.0, color=COLORS['dark'], lw=2)

    # STANDARD PATH (top)
    ax.text(7.0, 5.5, 'STANDARD PATH', ha='center', fontsize=11,
            fontweight='bold', color=COLORS['teal'])
    ax.text(7.0, 5.1, 'Cross-sectional models (linear_reg, rand_forest, boost_tree)',
            ha='center', fontsize=8, color=COLORS['gray'], style='italic')

    std_steps = [
        (5.5, 4.3, 'mold()\nformula\n\u2192 matrix', COLORS['teal']),
        (7.5, 4.3, 'engine\n.fit(X, y)', COLORS['blue']),
        (9.5, 4.3, 'forge() +\npredict(X)', COLORS['green']),
    ]

    add_arrow(ax, 4.35, 3.5, 5.0, 4.3, color=COLORS['teal'], lw=1.5)

    for i, (x, y, label, color) in enumerate(std_steps):
        add_box(ax, x, y, 1.6, 0.9, label, color, fontsize=8)
        if i < len(std_steps) - 1:
            add_arrow(ax, x + 0.85, y, std_steps[i+1][0] - 0.85, y,
                     color=COLORS['dark'], lw=1.5)

    # RAW PATH (bottom)
    ax.text(7.0, 0.3, 'RAW PATH', ha='center', fontsize=11,
            fontweight='bold', color=COLORS['coral'])
    ax.text(7.0, 0.7, 'Time series models (arima_reg, prophet_reg, exp_smoothing)',
            ha='center', fontsize=8, color=COLORS['gray'], style='italic')

    raw_steps = [
        (5.5, 1.5, 'Pass full\nDataFrame\n(with dates)', COLORS['coral']),
        (7.5, 1.5, 'engine\n.fit_raw(df)', COLORS['purple']),
        (9.5, 1.5, 'engine\n.predict_raw(df)', COLORS['amber']),
    ]

    add_arrow(ax, 4.35, 2.5, 5.0, 1.5, color=COLORS['coral'], lw=1.5)

    for i, (x, y, label, color) in enumerate(raw_steps):
        add_box(ax, x, y, 1.6, 0.9, label, color, fontsize=8)
        if i < len(raw_steps) - 1:
            add_arrow(ax, x + 0.85, y, raw_steps[i+1][0] - 0.85, y,
                     color=COLORS['dark'], lw=1.5)

    # Labels on decision branches
    ax.text(4.5, 4.0, 'Standard\nengine', ha='center', fontsize=7,
            color=COLORS['teal'], fontweight='bold')
    ax.text(4.5, 2.0, 'has\nfit_raw()', ha='center', fontsize=7,
            color=COLORS['coral'], fontweight='bold')

    fig.savefig(f'{OUT_DIR}/ch03-dual-path-architecture.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch03-dual-path-architecture.png')


def ch03_unified_interface():
    """scikit-learn vs statsmodels vs py-tidymodels unification."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('Two Ecosystems, One Interface', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # scikit-learn box
    sk_box = FancyBboxPatch(
        (0.5, 3.8), 3.5, 1.8,
        boxstyle="round,pad=0.15",
        facecolor=COLORS['light_blue'], edgecolor=COLORS['blue'], lw=1.5
    )
    ax.add_patch(sk_box)
    ax.text(2.25, 5.1, 'scikit-learn', ha='center', fontsize=11, fontweight='bold',
            color=COLORS['blue'])
    ax.text(2.25, 4.65, 'model.fit(X, y)', ha='center', fontsize=9, color=COLORS['dark'],
            family='monospace')
    ax.text(2.25, 4.3, 'model.predict(X)', ha='center', fontsize=9, color=COLORS['dark'],
            family='monospace')
    ax.text(2.25, 3.95, 'Separate X and y arrays', ha='center', fontsize=8,
            color=COLORS['gray'], style='italic')

    # statsmodels box
    sm_box = FancyBboxPatch(
        (6.0, 3.8), 3.5, 1.8,
        boxstyle="round,pad=0.15",
        facecolor=COLORS['light_green'], edgecolor=COLORS['green'], lw=1.5
    )
    ax.add_patch(sm_box)
    ax.text(7.75, 5.1, 'statsmodels', ha='center', fontsize=11, fontweight='bold',
            color=COLORS['green'])
    ax.text(7.75, 4.65, 'OLS.from_formula(...).fit()', ha='center', fontsize=9,
            color=COLORS['dark'], family='monospace')
    ax.text(7.75, 4.3, 'result.predict(df)', ha='center', fontsize=9,
            color=COLORS['dark'], family='monospace')
    ax.text(7.75, 3.95, 'Formula + DataFrame', ha='center', fontsize=8,
            color=COLORS['gray'], style='italic')

    # Arrows converging down
    add_arrow(ax, 2.25, 3.75, 4.5, 2.5, color=COLORS['dark'], lw=2)
    add_arrow(ax, 7.75, 3.75, 5.5, 2.5, color=COLORS['dark'], lw=2)

    # py-tidymodels unified box
    uni_box = FancyBboxPatch(
        (2.5, 0.5), 5.0, 2.0,
        boxstyle="round,pad=0.15",
        facecolor=COLORS['teal'], edgecolor='none', alpha=0.9
    )
    ax.add_patch(uni_box)
    ax.text(5.0, 2.1, 'py-tidymodels', ha='center', fontsize=12, fontweight='bold',
            color='white')
    ax.text(5.0, 1.65, 'spec.fit(df, formula)', ha='center', fontsize=10,
            color=COLORS['light_teal'], family='monospace')
    ax.text(5.0, 1.25, 'fit.predict(new_df)', ha='center', fontsize=10,
            color=COLORS['light_teal'], family='monospace')
    ax.text(5.0, 0.85, 'fit.extract_outputs()', ha='center', fontsize=10,
            color=COLORS['light_teal'], family='monospace')

    # Labels
    ax.text(5.0, 3.2, 'UNIFIES', ha='center', fontsize=10, fontweight='bold',
            color=COLORS['dark'])

    fig.savefig(f'{OUT_DIR}/ch03-unified-interface.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  ch03-unified-interface.png')


# ============================================================
# APPENDIX DIAGRAMS
# ============================================================

def appendix_recipe_step_ordering():
    """Column tracking through recipe steps - correct vs incorrect ordering."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    fig.suptitle('Recipe Step Ordering: Column Tracking', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], y=1.02)

    for idx, (ax, title, is_correct) in enumerate(zip(axes, ['Incorrect Order', 'Correct Order'],
                                                        [False, True])):
        ax.set_xlim(0, 6)
        ax.set_ylim(0, 7)
        ax.axis('off')
        border_color = COLORS['coral'] if not is_correct else COLORS['green']
        ax.set_title(title, fontsize=12, fontweight='bold', color=border_color, pad=10)

        if not is_correct:
            # Wrong order: filter first, then normalize named column
            steps = [
                ('Input', 'temp, humid, wind, sales', COLORS['dark'], 5.8),
                ('step_corr(threshold=0.9)', 'Removes "temp"\n(correlated)', COLORS['coral'], 4.5),
                ('step_normalize(["temp"])', 'KeyError!\n"temp" not found', COLORS['coral'], 3.2),
            ]
            # X mark
            ax.text(3.0, 1.5, '\u2717', fontsize=50, ha='center', va='center',
                    color=COLORS['coral'], fontweight='bold')
            ax.text(3.0, 0.8, 'Column removed before\nit was needed', ha='center',
                    fontsize=9, color=COLORS['coral'], style='italic')
        else:
            # Correct order: create, transform, then filter
            steps = [
                ('Input', 'temp, humid, wind, sales', COLORS['dark'], 5.8),
                ('step_normalize(\n  all_numeric_predictors())', 'Normalizes all numeric\n(adapts to survivors)', COLORS['green'], 4.5),
                ('step_corr(threshold=0.9)', 'Removes correlated\n(after normalization)', COLORS['green'], 3.2),
            ]
            # Check mark
            ax.text(3.0, 1.5, '\u2713', fontsize=50, ha='center', va='center',
                    color=COLORS['green'], fontweight='bold')
            ax.text(3.0, 0.8, 'Use selectors, filter last', ha='center',
                    fontsize=9, color=COLORS['green'], style='italic')

        for i, (step, desc, color, y) in enumerate(steps):
            box = FancyBboxPatch(
                (0.3, y - 0.45), 5.4, 0.9,
                boxstyle="round,pad=0.08",
                facecolor=ayu_dark.fill(color), edgecolor='none', alpha=0.15
            )
            ax.add_patch(box)

            ax.text(0.5, y + 0.15, step, fontsize=8, fontweight='bold', color=color,
                    family='monospace')
            ax.text(0.5, y - 0.2, desc, fontsize=7, color=COLORS['dark'])

            if i < len(steps) - 1:
                add_arrow(ax, 3.0, y - 0.5, 3.0, steps[i+1][3] + 0.5,
                         color=COLORS['gray'], lw=1.5)

    plt.tight_layout()
    fig.savefig(f'{OUT_DIR}/appendix-recipe-step-ordering.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  appendix-recipe-step-ordering.png')


def appendix_nan_handling_flow():
    """NaN handling decision flowchart."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8)
    ax.axis('off')
    ax.set_title('NaN Handling Decision Flow', fontsize=14, fontweight='bold',
                 color=COLORS['dark'], pad=15)

    # Start
    add_box(ax, 5.0, 7.3, 3.0, 0.7, 'Data has NaN values?', COLORS['dark'], fontsize=10)

    # No NaN branch
    add_arrow(ax, 6.55, 7.3, 8.5, 7.3, color=COLORS['green'], lw=2)
    ax.text(7.5, 7.55, 'No', fontsize=9, fontweight='bold', color=COLORS['green'])
    add_box(ax, 9.0, 7.3, 1.5, 0.6, 'Proceed', COLORS['green'], fontsize=9)

    # Yes branch
    add_arrow(ax, 5.0, 6.9, 5.0, 6.3, color=COLORS['coral'], lw=2)
    ax.text(5.3, 6.6, 'Yes', fontsize=9, fontweight='bold', color=COLORS['coral'])

    # Where are NaNs?
    diamond_x, diamond_y = 5.0, 5.8
    diamond = plt.Polygon(
        [(diamond_x, diamond_y + 0.5), (diamond_x + 1.2, diamond_y),
         (diamond_x, diamond_y - 0.5), (diamond_x - 1.2, diamond_y)],
        facecolor=COLORS['amber'], edgecolor='none'
    )
    ax.add_patch(diamond)
    ax.text(diamond_x, diamond_y, 'Where are\nNaNs?', ha='center', va='center',
            fontsize=8, fontweight='bold', color='white')

    # Target NaNs (left)
    add_arrow(ax, 3.8, 5.8, 2.0, 5.8, color=COLORS['dark'], lw=1.5)
    ax.text(2.9, 6.05, 'Target column', fontsize=8, color=COLORS['dark'])

    target_box = FancyBboxPatch(
        (0.3, 4.3), 3.4, 2.0,
        boxstyle="round,pad=0.12",
        facecolor=COLORS['light_red'], edgecolor=COLORS['coral'], lw=1.0
    )
    ax.add_patch(target_box)
    ax.text(2.0, 5.9, 'Target NaN Handling', ha='center', fontsize=9,
            fontweight='bold', color=COLORS['coral'])
    ax.text(2.0, 5.3, 'initial_time_split(\n  target="demand",\n  drop_na_target=True)',
            ha='center', fontsize=7, color=COLORS['dark'], family='monospace')
    ax.text(2.0, 4.6, 'Drops rows with NaN target\nbefore splitting', ha='center',
            fontsize=7, color=COLORS['gray'], style='italic')

    # Predictor NaNs (right)
    add_arrow(ax, 6.2, 5.8, 8.0, 5.8, color=COLORS['dark'], lw=1.5)
    ax.text(7.0, 6.05, 'Predictors', fontsize=8, color=COLORS['dark'])

    pred_box = FancyBboxPatch(
        (6.3, 4.0), 3.4, 2.2,
        boxstyle="round,pad=0.12",
        facecolor=COLORS['light_blue'], edgecolor=COLORS['blue'], lw=1.0
    )
    ax.add_patch(pred_box)
    ax.text(8.0, 5.7, 'Predictor NaN Handling', ha='center', fontsize=9,
            fontweight='bold', color=COLORS['blue'])

    pred_options = [
        ('Impute', 'step_impute_median()\nstep_impute_knn()', 5.1),
        ('Remove rows', 'step_naomit()', 4.6),
        ('Indicator', 'step_indicate_na()', 4.2),
    ]
    for label, code, y in pred_options:
        ax.text(7.0, y, f'{label}:', fontsize=7, fontweight='bold', color=COLORS['dark'])
        ax.text(8.8, y, code, fontsize=6, color=COLORS['dark'], family='monospace')

    # Recipe-generated NaNs (bottom center)
    add_arrow(ax, 5.0, 5.3, 5.0, 3.5, color=COLORS['dark'], lw=1.5)
    ax.text(5.3, 4.4, 'From lag/rolling\nsteps', fontsize=8, color=COLORS['dark'])

    gen_box = FancyBboxPatch(
        (3.0, 2.0), 4.0, 1.5,
        boxstyle="round,pad=0.12",
        facecolor=COLORS['light_green'], edgecolor=COLORS['green'], lw=1.0
    )
    ax.add_patch(gen_box)
    ax.text(5.0, 3.2, 'Recipe-Generated NaNs', ha='center', fontsize=9,
            fontweight='bold', color=COLORS['green'])
    ax.text(5.0, 2.7, 'step_lag() / step_rolling()\ncreate NaN in first rows',
            ha='center', fontsize=8, color=COLORS['dark'])
    ax.text(5.0, 2.2, 'Always add step_naomit()\nafter lag/rolling steps',
            ha='center', fontsize=8, color=COLORS['dark'], fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.2', facecolor=COLORS['light_amber'],
                      edgecolor=COLORS['amber'], lw=0.8))

    # Bottom rule
    ax.text(5.0, 0.7, 'Rule: Create features first, then remove NaN rows, then filter/select last',
            ha='center', fontsize=10, fontweight='bold', color=COLORS['dark'],
            bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['off_white'],
                      edgecolor=COLORS['dark'], lw=1.0))

    fig.savefig(f'{OUT_DIR}/appendix-nan-handling-flow.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  appendix-nan-handling-flow.png')


def appendix_column_name_reference():
    """Visual reference for py-tidymodels column naming conventions."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('py-tidymodels Column Name Quick Reference', fontsize=14,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    sections = [
        ('Predictions', COLORS['teal'], [
            ('.pred', 'Numeric predictions'),
            ('.pred_class', 'Classification labels'),
            ('.pred_lower / .pred_upper', 'Conformal intervals'),
        ], 5.0),
        ('extract_outputs()', COLORS['blue'], [
            ('actuals, fitted, forecast', 'Outputs DataFrame'),
            ('variable, coefficient, p_value', 'Coefficients DataFrame'),
            ('metric, value', 'Stats DataFrame'),
        ], 3.3),
        ('Common Mistakes', COLORS['coral'], [
            ('.pred  NOT  prediction', 'Use dot prefix'),
            ('metric  NOT  .metric', 'No dot on metric results'),
            ('value  NOT  .estimate', 'Not R column names'),
        ], 1.6),
    ]

    for section_name, color, items, y_start in sections:
        # Section header
        header_box = FancyBboxPatch(
            (0.5, y_start + 0.05), 9.0, 0.5,
            boxstyle="round,pad=0.06",
            facecolor=ayu_dark.fill(color), edgecolor='none', alpha=0.9
        )
        ax.add_patch(header_box)
        ax.text(5.0, y_start + 0.3, section_name, ha='center', fontsize=10,
                fontweight='bold', color='white')

        for i, (col, desc) in enumerate(items):
            y_item = y_start - 0.35 - i * 0.35
            ax.text(1.0, y_item, col, fontsize=9, fontweight='bold', color=color,
                    family='monospace')
            ax.text(5.5, y_item, desc, fontsize=9, color=COLORS['dark'])

    fig.savefig(f'{OUT_DIR}/appendix-column-name-reference.png', **SAVEFIG_KWARGS)
    plt.close(fig)
    print(f'  appendix-column-name-reference.png')


# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print('Generating Tier 1 diagrams...\n')

    print('Chapter 1: Software for Modeling')
    ch01_ecosystem_architecture()
    ch01_three_model_types()
    ch01_engine_abstraction()
    ch01_pit_of_success()

    print('\nChapter 2: A Python Data Science Primer')
    ch02_method_chaining()
    ch02_reshape_wide_long()
    ch02_groupby_split_apply_combine()

    print('\nChapter 3: Review of Python Modeling Fundamentals')
    ch03_mold_forge_pipeline()
    ch03_three_dataframe_output()
    ch03_dual_path_architecture()
    ch03_unified_interface()

    print('\nAppendix: Debugging')
    appendix_recipe_step_ordering()
    appendix_nan_handling_flow()
    appendix_column_name_reference()

    print(f'\nDone! Generated 14 diagrams in {OUT_DIR}/')
