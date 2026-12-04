#!/usr/bin/env python3
"""Figure for the chapter 39 causal-regime bake.

The training window is 20 zeros then 20 hundreds. ``step_detect_regime_causal``
labels the second half ``regime_2``. Baking eight later rows, all at -50, repeats
that last label. Seed is unused: the series is deterministic.

    python textbook/scripts/generate_ch39_panel_figures.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from textbook.ddods_styling_guide.graphics import ayu_dark  # noqa: E402

ayu_dark.apply()  # DDODS ayu night-owl theme

from py_recipes import recipe  # noqa: E402
from textbook.ddods_styling_guide.graphics.plot_theme import (  # noqa: E402
    COURSE_COLORS,
    apply_plot_theme,
)

OUT = REPO / "textbook" / "textbook" / "images" / "ch39_regime_bake_repeats_last.png"


def main() -> None:
    train = pd.DataFrame({"y": np.concatenate([np.zeros(20), np.full(20, 100.0)])})
    future = pd.DataFrame({"y": np.full(8, -50.0)})
    prepped = (
        recipe()
        .step_detect_regime_causal(columns=["y"], n_bkps=1, min_size=5, model="l2")
        .prep(train)
    )
    train_labels = prepped.bake(train)["regime_y"].tolist()
    future_labels = prepped.bake(future)["regime_y"].tolist()
    if train_labels[-1] != "regime_2" or set(future_labels) != {"regime_2"}:
        raise SystemExit(f"unexpected labels {train_labels[-1]} {future_labels}")

    apply_plot_theme()
    fig, ax = plt.subplots(figsize=(7.2, 3.4), dpi=100)
    colors = {"regime_1": COURSE_COLORS[1], "regime_2": COURSE_COLORS[2]}
    x_train = np.arange(40)
    for label, color in colors.items():
        mask = np.array(train_labels) == label
        ax.plot(
            x_train[mask],
            train["y"].to_numpy()[mask],
            color=color,
            lw=2.0,
            label=label.replace("_", " "),
        )
    x_future = np.arange(40, 48)
    ax.scatter(
        x_future,
        future["y"].to_numpy(),
        color=colors["regime_2"],
        s=36,
        zorder=3,
        label="future bake",
    )
    ax.axvline(39.5, color="#B0B8C0", lw=1.0)
    ax.set_title("Last label, repeated")
    ax.set_xlabel("Row")
    ax.set_ylabel("y")
    ax.legend(loc="center right")
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=100)
    plt.close(fig)
    print(OUT)


if __name__ == "__main__":
    main()
