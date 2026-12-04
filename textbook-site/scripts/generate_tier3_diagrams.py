"""
Generate concept diagrams for Tier 3 chapters:
Ch17, Ch27, Ch28, Ch29, Ch31, Ch32
(Ch4 and Ch30 are hands-on/practical, no concept diagrams needed)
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
SAVEFIG_KWARGS = {'dpi': 150, 'bbox_inches': 'tight', 'pad_inches': 0.3, 'facecolor': ayu_dark.AYU_BG}

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'docs', 'assets', 'images', 'concepts')
os.makedirs(OUT_DIR, exist_ok=True)


def add_rounded_box(ax, xy, width, height, text, color, text_color='white',
                    fontsize=10, fontweight='bold', alpha=1.0, linestyle='-',
                    edgecolor=None, linewidth=1.5, zorder=2):
    """Helper to add a rounded box with centered text."""
    x, y = xy
    box = FancyBboxPatch(
        (x, y), width, height,
        boxstyle="round,pad=0.08",
        facecolor=ayu_dark.fill(color), edgecolor=edgecolor or color,
        alpha=alpha, linewidth=linewidth, linestyle=linestyle,
        zorder=zorder
    )
    ax.add_patch(box)
    ax.text(x + width / 2, y + height / 2, text,
            ha='center', va='center', fontsize=fontsize,
            fontweight=fontweight, color=text_color, zorder=zorder + 1)
    return box


def draw_arrow(ax, start, end, color='#555555', style='->', lw=1.5,
               connectionstyle='arc3,rad=0', zorder=1):
    """Helper to draw an arrow between two points."""
    arrow = FancyArrowPatch(
        start, end,
        arrowstyle=style, color=color,
        lw=lw, connectionstyle=connectionstyle,
        zorder=zorder, mutation_scale=15
    )
    ax.add_patch(arrow)
    return arrow


# =========================================================================
# Ch17: Encoding Strategies Comparison
# =========================================================================
def ch17_encoding_strategies():
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.axis('off')
    ax.set_title('Categorical Encoding Strategies', fontsize=16,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    # Raw data column on left
    add_rounded_box(ax, (0.3, 2.5), 2.0, 2.0, 'Raw\nCategorical\nColumn',
                    COLORS['dark'], fontsize=11)

    # --- One-Hot (step_dummy) ---
    add_rounded_box(ax, (4.0, 5.5), 2.8, 1.2, 'One-Hot Encoding\nstep_dummy()',
                    COLORS['teal'], fontsize=10)
    draw_arrow(ax, (2.3, 4.2), (4.0, 6.1), COLORS['teal'], lw=2)
    # Example output
    ax.text(7.3, 6.3, 'red  blue  green', fontsize=8, fontfamily='monospace',
            color=COLORS['dark'], fontweight='bold')
    ax.text(7.3, 5.95, '  1     0     0', fontsize=8, fontfamily='monospace',
            color=COLORS['gray'])
    ax.text(7.3, 5.65, '  0     1     0', fontsize=8, fontfamily='monospace',
            color=COLORS['gray'])

    # --- Ordinal (step_integer) ---
    add_rounded_box(ax, (4.0, 3.5), 2.8, 1.2, 'Ordinal Encoding\nstep_integer()',
                    COLORS['blue'], fontsize=10)
    draw_arrow(ax, (2.3, 3.5), (4.0, 4.1), COLORS['blue'], lw=2)
    # Example output
    ax.text(7.3, 4.3, 'small -> 1', fontsize=8, fontfamily='monospace',
            color=COLORS['gray'])
    ax.text(7.3, 3.95, 'medium -> 2', fontsize=8, fontfamily='monospace',
            color=COLORS['gray'])
    ax.text(7.3, 3.65, 'large  -> 3', fontsize=8, fontfamily='monospace',
            color=COLORS['gray'])

    # --- Collapse Rare (step_other) ---
    add_rounded_box(ax, (4.0, 1.5), 2.8, 1.2, 'Collapse Rare\nstep_other()',
                    COLORS['amber'], fontsize=10)
    draw_arrow(ax, (2.3, 2.8), (4.0, 2.1), COLORS['amber'], lw=2)
    # Example output
    ax.text(7.3, 2.3, 'NYC, LA, Chicago', fontsize=8, fontfamily='monospace',
            color=COLORS['gray'])
    ax.text(7.3, 1.95, 'rare1, rare2 -> "other"', fontsize=8, fontfamily='monospace',
            color=COLORS['gray'])

    # When to use annotations
    ax.text(7.3, 5.2, 'Nominal vars, moderate\ncardinality (<50 levels)',
            fontsize=8, color=COLORS['teal'], style='italic')
    ax.text(7.3, 3.2, 'Ordered vars with\nnatural ranking',
            fontsize=8, color=COLORS['blue'], style='italic')
    ax.text(7.3, 1.5, 'High-cardinality vars\n(100+ levels)',
            fontsize=8, color=COLORS['amber'], style='italic')

    # Pipeline order note at bottom
    ax.text(5.5, 0.4,
            'Pipeline order: step_other() -> step_novel() -> step_integer() -> step_dummy() -> step_normalize()',
            fontsize=9, ha='center', va='center', color=COLORS['dark'],
            fontweight='bold', style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['light_green'],
                      edgecolor=COLORS['green'], alpha=0.7))

    fig.savefig(os.path.join(OUT_DIR, 'ch17-encoding-strategies.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch17-encoding-strategies.png")


# =========================================================================
# Ch27: Model Storytelling Pipeline
# =========================================================================
def ch27_storytelling_pipeline():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('Model Storytelling Pipeline', fontsize=16,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    # Input: Fitted Model
    add_rounded_box(ax, (0.3, 2.0), 1.8, 2.0, 'Fitted\nModel', COLORS['dark'],
                    fontsize=11)

    # ModelStory
    add_rounded_box(ax, (2.8, 2.0), 1.8, 2.0, 'ModelStory\nAnalysis', COLORS['teal'],
                    fontsize=11)
    draw_arrow(ax, (2.1, 3.0), (2.8, 3.0), COLORS['dark'], lw=2)

    # Three analysis branches
    y_positions = [4.8, 3.0, 1.2]
    labels = ['Feature\nImportance', 'Relationship\nVisualization', 'Causal vs\nPredictive']
    branch_colors = [COLORS['blue'], COLORS['purple'], COLORS['coral']]

    for i, (y, label, c) in enumerate(zip(y_positions, labels, branch_colors)):
        add_rounded_box(ax, (5.3, y - 0.5), 1.8, 1.0, label, c, fontsize=9)
        draw_arrow(ax, (4.6, 3.0), (5.3, y), c, lw=1.5,
                   connectionstyle=f'arc3,rad={0.3 * (1 - i)}')

    # Convergence to outputs
    output_x = 7.8
    # Narratives
    add_rounded_box(ax, (output_x, 3.8), 1.6, 1.0, 'Executive\nSummary', COLORS['green'],
                    fontsize=9)
    # Dashboard
    add_rounded_box(ax, (output_x, 2.3), 1.6, 1.0, 'Interactive\nDashboard', COLORS['green'],
                    fontsize=9)
    # Report
    add_rounded_box(ax, (output_x, 0.8), 1.6, 1.0, 'HTML/PDF\nReport', COLORS['green'],
                    fontsize=9)

    for y_from in y_positions:
        for y_to in [4.3, 2.8, 1.3]:
            draw_arrow(ax, (7.1, y_from), (output_x, y_to), COLORS['gray'],
                       lw=0.8, style='->')

    # StorySet extension
    ax.text(10.0, 4.5, 'StorySet', fontsize=10, fontweight='bold',
            color=COLORS['amber'])
    ax.text(10.0, 4.1, 'Multi-model\nconsensus', fontsize=8, color=COLORS['gray'])
    draw_arrow(ax, (9.4, 4.3), (10.0, 4.3), COLORS['amber'], lw=1.5)

    # Audience labels
    ax.text(10.0, 3.3, 'Stakeholders', fontsize=8, color=COLORS['dark'],
            style='italic')
    ax.text(10.0, 2.8, '& Decision', fontsize=8, color=COLORS['dark'],
            style='italic')
    ax.text(10.0, 2.3, 'Makers', fontsize=8, color=COLORS['dark'],
            style='italic')

    fig.savefig(os.path.join(OUT_DIR, 'ch27-storytelling-pipeline.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch27-storytelling-pipeline.png")


# =========================================================================
# Ch27: Causal vs Predictive Distinction
# =========================================================================
def ch27_causal_vs_predictive():
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('Causal Drivers vs Predictive Indicators', fontsize=16,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    # Central target
    add_rounded_box(ax, (3.8, 2.2), 2.4, 1.6, 'Target\nVariable\n(Sales)',
                    COLORS['dark'], fontsize=11)

    # Causal drivers (left, green)
    causal_features = ['Promotion\nSpend', 'Price\nChange', 'Store\nHours']
    causal_y = [5.0, 3.5, 1.0]
    for i, (label, y) in enumerate(zip(causal_features, causal_y)):
        add_rounded_box(ax, (0.2, y - 0.4), 1.6, 0.8, label, COLORS['green'],
                        fontsize=9)
        draw_arrow(ax, (1.8, y), (3.8, 3.0), COLORS['green'], lw=2,
                   connectionstyle=f'arc3,rad={0.2 * (1 - i)}')

    # Predictive indicators (right, blue)
    pred_features = ['Weather\nForecast', 'Competitor\nPrice', 'Google\nTrends']
    pred_y = [5.0, 3.5, 1.0]
    for i, (label, y) in enumerate(zip(pred_features, pred_y)):
        add_rounded_box(ax, (8.2, y - 0.4), 1.6, 0.8, label, COLORS['blue'],
                        fontsize=9)
        draw_arrow(ax, (8.2, y), (6.2, 3.0), COLORS['blue'], lw=2,
                   style='->', connectionstyle=f'arc3,rad={-0.2 * (1 - i)}')

    # Labels
    ax.text(1.0, 5.7, 'CAUSAL DRIVERS', fontsize=11, fontweight='bold',
            color=COLORS['green'], ha='center')
    ax.text(1.0, 5.3, 'Can change outcomes', fontsize=8, color=COLORS['green'],
            ha='center', style='italic')

    ax.text(9.0, 5.7, 'PREDICTIVE ONLY', fontsize=11, fontweight='bold',
            color=COLORS['blue'], ha='center')
    ax.text(9.0, 5.3, 'Correlated, not causal', fontsize=8, color=COLORS['blue'],
            ha='center', style='italic')

    # Arrow style legend
    ax.annotate('', xy=(2.5, 0.3), xytext=(1.5, 0.3),
                arrowprops=dict(arrowstyle='->', color=COLORS['green'], lw=2))
    ax.text(2.7, 0.3, '= "Pull this lever"', fontsize=8, va='center',
            color=COLORS['green'])

    ax.annotate('', xy=(7.5, 0.3), xytext=(6.5, 0.3),
                arrowprops=dict(arrowstyle='->', color=COLORS['blue'], lw=2))
    ax.text(7.7, 0.3, '= "Monitor this signal"', fontsize=8, va='center',
            color=COLORS['blue'])

    fig.savefig(os.path.join(OUT_DIR, 'ch27-causal-vs-predictive.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch27-causal-vs-predictive.png")


# =========================================================================
# Ch28: Vintage Backtesting Timeline
# =========================================================================
def ch28_vintage_backtesting():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')
    ax.set_title('Vintage Backtesting: Point-in-Time Cross-Validation',
                 fontsize=16, fontweight='bold', color=COLORS['dark'], pad=15)

    # Time axis
    ax.annotate('', xy=(11.5, 1.0), xytext=(0.5, 1.0),
                arrowprops=dict(arrowstyle='->', color=COLORS['dark'], lw=2))
    ax.text(6.0, 0.5, 'Observation Date', fontsize=11, ha='center',
            fontweight='bold', color=COLORS['dark'])

    # Vintage axis (vertical)
    ax.annotate('', xy=(0.5, 6.5), xytext=(0.5, 1.0),
                arrowprops=dict(arrowstyle='->', color=COLORS['dark'], lw=2))
    ax.text(0.3, 3.5, 'Vintage Date\n(As-of Date)', fontsize=9, ha='center',
            fontweight='bold', color=COLORS['dark'], rotation=90)

    # Three vintage folds
    vintages = [
        {'label': 'Fold 1', 'y': 5.5, 'train_end': 5.5, 'test_start': 5.5, 'test_end': 7.5},
        {'label': 'Fold 2', 'y': 4.0, 'train_end': 7.0, 'test_start': 7.0, 'test_end': 9.0},
        {'label': 'Fold 3', 'y': 2.5, 'train_end': 8.5, 'test_start': 8.5, 'test_end': 10.5},
    ]

    for v in vintages:
        y = v['y']
        # Training window (green)
        train_w = v['train_end'] - 1.5
        ax.barh(y, train_w, left=1.5, height=0.6, color=COLORS['green'],
                alpha=0.6, edgecolor=COLORS['green'], linewidth=1)
        # Test window (coral)
        test_w = v['test_end'] - v['test_start']
        ax.barh(y, test_w, left=v['test_start'], height=0.6, color=COLORS['coral'],
                alpha=0.6, edgecolor=COLORS['coral'], linewidth=1)
        # Vintage marker (triangle)
        ax.plot(v['train_end'], y, marker='v', markersize=10, color=COLORS['teal'],
                zorder=5)
        # Label
        ax.text(0.9, y, v['label'], fontsize=9, fontweight='bold',
                color=COLORS['dark'], va='center', ha='center')

    # Revision lines (dashed) showing data revisions
    for x in [3.5, 5.5, 7.0]:
        ax.axvline(x=x, ymin=0.15, ymax=0.85, color=COLORS['gray'],
                   linestyle=':', linewidth=1, alpha=0.5)

    # Legend
    legend_y = 6.5
    ax.barh(legend_y, 1.0, left=3.5, height=0.3, color=COLORS['green'], alpha=0.6)
    ax.text(4.8, legend_y, 'Training (data known at vintage date)', fontsize=8,
            va='center', color=COLORS['dark'])
    ax.barh(legend_y - 0.5, 1.0, left=3.5, height=0.3, color=COLORS['coral'], alpha=0.6)
    ax.text(4.8, legend_y - 0.5, 'Test / Forecast window', fontsize=8,
            va='center', color=COLORS['dark'])
    ax.plot(3.5, legend_y - 1.0, marker='v', markersize=8, color=COLORS['teal'])
    ax.text(3.8, legend_y - 1.0, 'Vintage date (forecast origin)', fontsize=8,
            va='center', color=COLORS['dark'])

    # Key insight box
    ax.text(6.0, 6.7, 'Key: Models only see data available at the vintage date -- no future revisions leak in',
            fontsize=9, ha='center', va='center', color=COLORS['dark'],
            fontweight='bold', style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['light_blue'],
                      edgecolor=COLORS['blue'], alpha=0.6))

    fig.savefig(os.path.join(OUT_DIR, 'ch28-vintage-backtesting.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch28-vintage-backtesting.png")


# =========================================================================
# Ch29: MLflow Model Lifecycle
# =========================================================================
def ch29_mlflow_lifecycle():
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('MLflow Experiment Tracking Lifecycle', fontsize=16,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    # Top row: Experiment tracking flow
    stages_top = [
        ('Experiment\n& Train', COLORS['blue'], 0.5, 4.5),
        ('Log Params\n& Metrics', COLORS['teal'], 3.0, 4.5),
        ('Save Model\nArtifacts', COLORS['purple'], 5.5, 4.5),
    ]
    for label, color, x, y in stages_top:
        add_rounded_box(ax, (x, y), 2.0, 1.2, label, color, fontsize=10)

    draw_arrow(ax, (2.5, 5.1), (3.0, 5.1), COLORS['dark'], lw=2)
    draw_arrow(ax, (5.0, 5.1), (5.5, 5.1), COLORS['dark'], lw=2)

    # Bottom row: Registry lifecycle
    stages_bottom = [
        ('Register\nModel', COLORS['gray'], 0.5, 1.5),
        ('Staging\n(Validate)', COLORS['amber'], 3.0, 1.5),
        ('Production\n(Deploy)', COLORS['green'], 5.5, 1.5),
        ('Archived', COLORS['coral'], 8.0, 1.5),
    ]
    for label, color, x, y in stages_bottom:
        add_rounded_box(ax, (x, y), 2.0, 1.2, label, color, fontsize=10)

    draw_arrow(ax, (2.5, 2.1), (3.0, 2.1), COLORS['dark'], lw=2)
    draw_arrow(ax, (5.0, 2.1), (5.5, 2.1), COLORS['dark'], lw=2)
    draw_arrow(ax, (7.5, 2.1), (8.0, 2.1), COLORS['dark'], lw=2)

    # Connect top to bottom (save -> register)
    draw_arrow(ax, (6.5, 4.5), (1.5, 2.7), COLORS['purple'], lw=1.5,
               connectionstyle='arc3,rad=-0.3')

    # Monitoring loop from Production
    add_rounded_box(ax, (8.0, 4.0), 2.0, 1.2, 'Monitor\n& Detect Drift', COLORS['teal'],
                    fontsize=9)
    draw_arrow(ax, (6.5, 2.7), (8.0, 4.3), COLORS['green'], lw=1.5,
               connectionstyle='arc3,rad=-0.2')
    # Retrain arrow back to top
    draw_arrow(ax, (9.0, 5.2), (2.5, 5.2), COLORS['coral'], lw=1.5,
               connectionstyle='arc3,rad=0.3', style='->')
    ax.text(5.5, 5.7, 'Retrain if drift detected', fontsize=8,
            color=COLORS['coral'], ha='center', style='italic')

    # Section labels
    ax.text(4.0, 3.6, 'EXPERIMENT TRACKING', fontsize=9, fontweight='bold',
            color=COLORS['dark'], ha='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor=COLORS['gray'], alpha=0.8))
    ax.text(4.5, 0.8, 'MODEL REGISTRY LIFECYCLE', fontsize=9, fontweight='bold',
            color=COLORS['dark'], ha='center',
            bbox=dict(boxstyle='round,pad=0.2', facecolor='white',
                      edgecolor=COLORS['gray'], alpha=0.8))

    fig.savefig(os.path.join(OUT_DIR, 'ch29-mlflow-lifecycle.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch29-mlflow-lifecycle.png")


# =========================================================================
# Ch31: Financial Indicators Hierarchy
# =========================================================================
def ch31_financial_indicators():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 7)
    ax.axis('off')
    ax.set_title('Financial Feature Engineering Pipeline', fontsize=16,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    # OHLCV data source at top
    add_rounded_box(ax, (4.0, 5.8), 4.0, 0.9, 'OHLCV Price Data  (Open, High, Low, Close, Volume)',
                    COLORS['dark'], fontsize=10)

    # Five indicator categories in a fan
    categories = [
        ('step_oscillators()\nRSI, MACD, Stochastic', COLORS['teal'], 0.3, 3.8),
        ('step_volatility()\nBollinger Bands, ATR', COLORS['blue'], 2.5, 3.8),
        ('step_trend()\nADX, DI+, DI-', COLORS['purple'], 4.7, 3.8),
        ('step_risk()\nDrawdown, Hurst', COLORS['coral'], 6.9, 3.8),
        ('step_detect_regime()\nChangepoint Detection', COLORS['amber'], 9.1, 3.8),
    ]

    for label, color, x, y in categories:
        add_rounded_box(ax, (x, y), 2.3, 1.2, label, color, fontsize=8.5)
        draw_arrow(ax, (6.0, 5.8), (x + 1.15, y + 1.2), color, lw=1.5,
                   connectionstyle='arc3,rad=0')

    # Signal type annotations below each
    annotations = [
        (1.45, 3.5, 'Momentum\n(speed/direction)', COLORS['teal']),
        (3.65, 3.5, 'Uncertainty\n(dispersion)', COLORS['blue']),
        (5.85, 3.5, 'Trend Strength\n(0-100 scale)', COLORS['purple']),
        (8.05, 3.5, 'Risk Metrics\n(loss/persistence)', COLORS['coral']),
        (10.25, 3.5, 'Structural\nBreaks', COLORS['amber']),
    ]
    for x, y, txt, c in annotations:
        ax.text(x, y, txt, fontsize=7.5, ha='center', va='top',
                color=c, style='italic')

    # Convergence to model
    add_rounded_box(ax, (3.5, 1.0), 5.0, 1.2, 'Forecasting Model  (boost_tree, arima_reg, ...)\nwith step_naomit() to handle indicator warm-up NaNs',
                    COLORS['green'], fontsize=9)

    for _, _, cx, _ in categories:
        draw_arrow(ax, (cx + 1.15, 3.8), (6.0, 2.2), COLORS['gray'], lw=1,
                   connectionstyle='arc3,rad=0')

    # Panel data note
    ax.text(6.0, 0.4, 'All steps support panel data via group_col="ticker" for multi-asset analysis',
            fontsize=9, ha='center', va='center', color=COLORS['dark'],
            fontweight='bold', style='italic',
            bbox=dict(boxstyle='round,pad=0.4', facecolor=COLORS['light_blue'],
                      edgecolor=COLORS['blue'], alpha=0.6))

    fig.savefig(os.path.join(OUT_DIR, 'ch31-financial-indicators.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch31-financial-indicators.png")


# =========================================================================
# Ch32: Production Pipeline Overview
# =========================================================================
def ch32_production_pipeline():
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis('off')
    ax.set_title('Production ML Pipeline with py-tidymodels', fontsize=16,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    # Main pipeline stages (left to right)
    stages = [
        ('Data\nIngestion\n+ NaN Handling', COLORS['dark'], 0.3, 3.0,
         'target=\ndrop_na_target=True'),
        ('Feature\nEngineering\n(Recipes)', COLORS['teal'], 2.6, 3.0,
         'closed="left"\nexclude_current=True'),
        ('Model Search\n(WorkflowSet)\nn_jobs=-1', COLORS['blue'], 5.0, 3.0,
         'generate_formula_\ncombinations()'),
        ('Evaluate\n& Tune\n(CV / Racing)', COLORS['purple'], 7.4, 3.0,
         'fit_resamples()\ntune_grid()'),
        ('Uncertainty\nQuantification\n(Conformal)', COLORS['green'], 9.8, 3.0,
         'conformal_predict()\nalpha=0.05'),
    ]

    for i, (label, color, x, y, detail) in enumerate(stages):
        add_rounded_box(ax, (x, y), 2.0, 1.8, label, color, fontsize=9)
        # Detail text below
        ax.text(x + 1.0, y - 0.4, detail, fontsize=7, ha='center', va='top',
                color=color, fontfamily='monospace', style='italic')

    # Arrows between stages
    for i in range(len(stages) - 1):
        x1 = stages[i][2] + 2.0
        x2 = stages[i + 1][2]
        draw_arrow(ax, (x1, 3.9), (x2, 3.9), COLORS['dark'], lw=2)

    # Deploy/Monitor at end
    add_rounded_box(ax, (10.5, 5.3), 2.0, 0.9, 'Deploy\n& Monitor', COLORS['coral'],
                    fontsize=9)
    draw_arrow(ax, (10.8, 4.8), (11.0, 5.3), COLORS['coral'], lw=1.5,
               connectionstyle='arc3,rad=-0.2')

    # Retrain loop
    draw_arrow(ax, (10.5, 5.7), (1.3, 5.7), COLORS['coral'], lw=1.5, style='->')
    ax.text(5.5, 6.0, 'Drift detected -> Retrain', fontsize=8, ha='center',
            color=COLORS['coral'], fontweight='bold', style='italic')

    # Blueprint serialization note
    add_rounded_box(ax, (4.5, 0.3), 4.0, 0.8,
                    'Blueprint: Immutable, picklable, ensures reproducibility',
                    COLORS['gray'], text_color='white', fontsize=8.5)

    # Arrow from blueprint to pipeline
    draw_arrow(ax, (6.5, 1.1), (6.5, 3.0), COLORS['gray'], lw=1, style='->')

    fig.savefig(os.path.join(OUT_DIR, 'ch32-production-pipeline.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch32-production-pipeline.png")


# =========================================================================
# Ch32: Data Leakage Prevention
# =========================================================================
def ch32_leakage_prevention():
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 6)
    ax.axis('off')
    ax.set_title('Data Leakage Prevention in Time Series Features', fontsize=16,
                 fontweight='bold', color=COLORS['dark'], pad=15)

    # Time series visualization
    # Time points
    n_points = 12
    x_vals = np.linspace(1.0, 10.0, n_points)
    y_base = 3.0
    np.random.seed(42)
    y_vals = y_base + np.cumsum(np.random.randn(n_points) * 0.15)

    # Plot time series
    ax.plot(x_vals, y_vals, 'o-', color=COLORS['dark'], lw=2, markersize=6, zorder=3)

    # Highlight current point (t)
    t_idx = 7
    ax.plot(x_vals[t_idx], y_vals[t_idx], 'o', color=COLORS['coral'],
            markersize=12, zorder=5)
    ax.text(x_vals[t_idx], y_vals[t_idx] + 0.25, 't (current)', fontsize=9,
            ha='center', fontweight='bold', color=COLORS['coral'])

    # WRONG: window includes current (top box, red)
    wrong_start, wrong_end = t_idx - 3, t_idx
    ax.axvspan(x_vals[wrong_start], x_vals[wrong_end], ymin=0.55, ymax=0.95,
               color=COLORS['light_red'], alpha=0.4)
    ax.text(5.5, 5.3, 'WRONG: closed="right" (includes t)',
            fontsize=10, fontweight='bold', color=COLORS['coral'], ha='center')
    ax.text(5.5, 4.9, 'Rolling window [t-3, t] leaks current observation',
            fontsize=8, color=COLORS['coral'], ha='center', style='italic')

    # RIGHT: window excludes current (bottom box, green)
    right_start, right_end = t_idx - 4, t_idx - 1
    ax.axvspan(x_vals[right_start], x_vals[right_end], ymin=0.1, ymax=0.45,
               color=COLORS['light_green'], alpha=0.4)
    ax.text(5.5, 1.5, 'CORRECT: closed="left" (excludes t) -- py-tidymodels default',
            fontsize=10, fontweight='bold', color=COLORS['green'], ha='center')
    ax.text(5.5, 1.1, 'Rolling window [t-4, t-1] uses only past data',
            fontsize=8, color=COLORS['green'], ha='center', style='italic')

    # Bracket annotations
    for pt in range(wrong_start, wrong_end + 1):
        ax.plot(x_vals[pt], y_vals[pt], 's', color=COLORS['coral'],
                markersize=8, alpha=0.5, zorder=4)

    for pt in range(right_start, right_end + 1):
        ax.plot(x_vals[pt], y_vals[pt], 's', color=COLORS['green'],
                markersize=8, alpha=0.5, zorder=4)

    # Time axis label
    ax.text(5.5, 0.4, 'step_rolling(closed="left")  and  step_expanding(exclude_current=True)',
            fontsize=9, ha='center', fontweight='bold', color=COLORS['dark'],
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.3', facecolor=COLORS['light_blue'],
                      edgecolor=COLORS['blue'], alpha=0.6))

    fig.savefig(os.path.join(OUT_DIR, 'ch32-leakage-prevention.png'), **SAVEFIG_KWARGS)
    plt.close(fig)
    print("  [OK] ch32-leakage-prevention.png")


# =========================================================================
# Main
# =========================================================================
if __name__ == '__main__':
    print("Generating Tier 3 concept diagrams...")
    ch17_encoding_strategies()
    ch27_storytelling_pipeline()
    ch27_causal_vs_predictive()
    ch28_vintage_backtesting()
    ch29_mlflow_lifecycle()
    ch31_financial_indicators()
    ch32_production_pipeline()
    ch32_leakage_prevention()
    print(f"\nDone! 8 diagrams saved to {os.path.abspath(OUT_DIR)}")
