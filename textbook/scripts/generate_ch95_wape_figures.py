#!/usr/bin/env python3
"""Regenerate the Chapter 95 WAPE-versus-MAPE figure.

    python textbook/scripts/generate_ch95_wape_figures.py [OUT_DIR]

The bars are Libya crude production, 2008 through 2015, scored with the
same two forecasts as the chapter: last month, and the last month that
was not recorded as zero. Nothing is typed in by hand.
"""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from textbook.ddods_styling_guide.graphics import ayu_dark  # noqa: E402

ayu_dark.apply()  # DDODS ayu night-owl theme

import numpy as np
import pandas as pd

from textbook.ddods_styling_guide.graphics.plot_theme import COURSE_COLORS, apply_plot_theme
from py_yardstick import mape, wape

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"
DPI = 150


def libya_scores():
    """Return (mape_naive, mape_skip, wape_naive, wape_skip) from the chapter's file."""
    jodi = pd.read_csv(REPO_ROOT / "_md/__data/jodi_crude_production_data.csv", parse_dates=["date"])
    wide = jodi.pivot(index="date", columns="country", values="value").sort_index()
    libya = wide["Libya"]
    frame = pd.DataFrame({
        "truth": libya,
        "naive": libya.shift(1),
        "skip_zero": libya.replace(0, np.nan).ffill().shift(1),
    }).loc["2008":"2015"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        scores = {}
        for name in ("naive", "skip_zero"):
            scores[("mape", name)] = float(mape(frame["truth"], frame[name])["value"].iloc[0])
            scores[("wape", name)] = float(wape(frame["truth"], frame[name])["value"].iloc[0])
    return scores


def build(out_dir: Path = DEFAULT_OUT) -> Path:
    apply_plot_theme()
    scores = libya_scores()
    labels = ["naive", "skip zero"]
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.8))
    for ax, metric, title in (
        (axes[0], "mape", "MAPE, zeros dropped"),
        (axes[1], "wape", "WAPE, zeros kept"),
    ):
        vals = [scores[(metric, "naive")], scores[(metric, "skip_zero")]]
        ax.bar(labels, vals, color=COURSE_COLORS[:2], width=0.62)
        ax.set_title(title)
        ax.set_ylabel(metric.upper())
        for x, val in enumerate(vals):
            shown = f"{val:.1f}" if metric == "mape" else f"{val:.3f}"
            ax.text(x, val, shown, ha="center", va="bottom", fontsize=10)
    fig.tight_layout()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "ch95_mape_vs_wape.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    print(build(out))


if __name__ == "__main__":
    main()
