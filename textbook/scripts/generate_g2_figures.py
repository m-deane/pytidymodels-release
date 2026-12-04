# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate Wave G2 teaching figures: classification, genetic tune, encoding.

Original diagrams only — no fake product UI screenshots.
Palette and card helpers match Wave C (emerald / Material teal).
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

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
    PURPLE,
    PURPLE_BG,
    TEAL,
    TEAL_BG,
    _arrow,
    _card,
    _new,
    _save,
    _title,
)


def _note(ax, text, y=0.07):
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


def classification_pipeline():
    fig, ax = _new(13.2, 5.2)
    _title(ax, "Classification path: mode → predict type → live yardstick names")
    steps = [
        ("Split", "initial_split()\nhold out test", BLUE_BG, BLUE),
        ("Recipe", "dummy / target_encode\nprep on train only", GREEN_BG, GREEN),
        ("Spec", 'set_mode("classification")\nnaive_bayes / trees', ORANGE_BG, ORANGE),
        ("Predict", 'type="class" → .pred_class\ntype="prob" → .pred_<level>', PURPLE_BG, PURPLE),
        ("Score", "metric_set(\naccuracy, f_meas, roc_auc)", TEAL_BG, TEAL),
    ]
    n = len(steps)
    width, gap, left = 0.168, 0.028, 0.03
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.24, width, 0.54, bg, edge, title, sub, 12, 8)
        if i < n - 1:
            _arrow(ax, x + width, 0.51, x + width + gap, 0.51)
    _note(
        ax,
        "Public functions are f_meas / roc_auc / bal_accuracy — not f1_score / auc_roc / balanced_accuracy. "
        "logistic_bayes uses .pred_prob; sklearn classifiers use .pred_<class>.",
    )
    _save(fig, "ch46_classification_pipeline.png")


def genetic_tune_loop():
    fig, ax = _new(13.0, 5.4)
    _title(ax, "tune_genetic: population → fitness → next generation")
    steps = [
        ("Init", "population_size\nrandom individuals", BLUE_BG, BLUE),
        ("Fitness", "CV per candidate\nvia tune_grid", GREEN_BG, GREEN),
        ("Select", "tournament / roulette / rank\nelite_count kept", ORANGE_BG, ORANGE),
        ("Vary", "crossover_rate\nmutation_rate", PURPLE_BG, PURPLE),
        ("Stop", "n_generations\nor no_improve", TEAL_BG, TEAL),
    ]
    n = len(steps)
    width, gap, left = 0.168, 0.028, 0.03
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.28, width, 0.50, bg, edge, title, sub, 12, 8)
        if i < n - 1:
            _arrow(ax, x + width, 0.53, x + width + gap, 0.53)
    # Return arrow under the row: last → first (next generation)
    ax.annotate(
        "",
        xy=(left + width / 2, 0.26),
        xytext=(left + 4 * (width + gap) + width / 2, 0.26),
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.4, mutation_scale=12),
    )
    ax.text(
        0.5,
        0.20,
        "next generation  ·  same TuneResults API as the other seven methods",
        ha="center",
        va="center",
        fontsize=8.5,
        color=MUTED,
        transform=ax.transAxes,
    )
    _note(
        ax,
        "Eighth official py_tune method. use_raw_evaluator=True is formula + sklearn only. "
        "Not step_select_genetic_algorithm (Chapter 33).",
        y=0.08,
    )
    _save(fig, "ch14_genetic_tune_loop.png")


def encoding_comparison():
    fig, ax = _new(13.2, 5.6)
    _title(ax, "Encoding comparison: unsupervised vs supervised (outcome at prep)")
    unsupervised = [
        ("step_dummy", "One-hot; drop a\nreference unless one_hot", BLUE_BG, BLUE),
        ("step_other", "Collapse rare\nlevels to 'other'", GREEN_BG, GREEN),
        ("step_novel", "Unseen-at-predict\nbucket", ORANGE_BG, ORANGE),
        ("step_integer", "Ordinal codes\nfor ordered factors", PURPLE_BG, PURPLE),
    ]
    supervised = [
        ("step_target_encode", "Smoothed mean of y\nper level (sklearn)", TEAL_BG, TEAL),
        ("step_woe", "ln(%event/%non-event)\nbinary y only", BLUE_BG, BLUE),
        ("step_quantile_encode", "Smoothed quantile of y\n(default median)", GREEN_BG, GREEN),
    ]
    ax.text(0.5, 0.86, "Unsupervised — no outcome", ha="center", fontsize=10, color=MUTED, transform=ax.transAxes)
    for i, (title, sub, bg, edge) in enumerate(unsupervised):
        _card(ax, 0.03 + i * 0.245, 0.52, 0.23, 0.30, bg, edge, title, sub, 10.5, 7.5)
    ax.text(0.5, 0.46, "Supervised — outcome= required at Recipe.prep(train)", ha="center", fontsize=10, color=MUTED, transform=ax.transAxes)
    for i, (title, sub, bg, edge) in enumerate(supervised):
        _card(ax, 0.10 + i * 0.28, 0.12, 0.26, 0.30, bg, edge, title, sub, 10.5, 7.5)
    _note(
        ax,
        "Supervised encoders are in _SUPERVISED_STEP_TYPE_NAMES. Never bake test through a prep that saw test y. "
        "Argument-level detail: Chapter 35.",
        y=0.05,
    )
    _save(fig, "ch17_supervised_encoding.png")


def main():
    classification_pipeline()
    genetic_tune_loop()
    encoding_comparison()


if __name__ == "__main__":
    main()
