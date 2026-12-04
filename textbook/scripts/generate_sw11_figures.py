#!/usr/bin/env python3
"""Figures for the December 2026 submodule textbook pass.

    python textbook/scripts/generate_sw11_figures.py

Writes three new files under textbook/textbook/images. It does not replace
ch44_mcp_tool_map.png. Style A builders draw the flows. The curve chart uses
apply_plot_theme and the same seed as chapter 130.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from textbook.ddods_styling_guide import flow_diagram, save
from textbook.ddods_styling_guide.graphics.plot_theme import (
    COURSE_COLORS,
    apply_plot_theme,
)
from textbook.ddods_styling_guide.graphics.tokens import DPI

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images"


def _curves():
    from py_interpret import partial_effects
    from py_parsnip import linear_reg

    rng = np.random.default_rng(0)
    x1 = rng.normal(size=80)
    x2 = rng.normal(size=80)
    frame = pd.DataFrame({"y": 2.0 * x1 - 0.5 * x2, "x1": x1, "x2": x2})
    fit = linear_reg().fit(frame, "y ~ x1 + x2")
    native = partial_effects(fit, feature="x1", grid_resolution=8)
    centred = partial_effects(fit, feature="x1", grid_resolution=8, engine="sensitivity")
    return native, centred


def write_curves(out: Path) -> Path:
    apply_plot_theme()
    native, centred = _curves()
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(
        native["x_grid"],
        native["y_effect"],
        color=COURSE_COLORS[0],
        marker="o",
        label="native average",
    )
    ax.plot(
        centred["x_grid"],
        centred["y_effect"],
        color=COURSE_COLORS[1],
        marker="o",
        label="centred sensitivity",
    )
    ax.axhline(0.0, color="#95A5A6", linewidth=0.8)
    ax.set_xlabel("x1")
    ax.set_ylabel("y effect")
    ax.set_title("Same slope, two scales")
    ax.legend(frameon=False)
    fig.tight_layout()
    path = out / "sw11_two_pdp_curves.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def write_flows(out: Path) -> list[Path]:
    groups = flow_diagram(
        [
            {"label": "Discover", "sub": "35 tools", "color": "mint"},
            {"label": "Tune", "sub": "40 tools", "color": "blue"},
            {"label": "Analysis", "sub": "8 tools", "color": "lavender"},
            {"label": "Plan", "sub": "31 tools", "color": "amber"},
        ],
        title="114 tools across 20 modules",
        footnote="Discover 35, tune 40, analysis 8, plan 31. Interpretation is 2 of the 8.",
    )
    chain = flow_diagram(
        [
            {"label": "Signal", "sub": "half-life", "color": "blue"},
            {"label": "Backtest", "sub": "audit the fold", "color": "amber"},
            {"label": "Optimise", "sub": "hold the target", "color": "lavender"},
            {"label": "Story", "sub": "decision note", "color": "mint"},
        ],
        title="One series, four questions",
        footnote="Chapter 131. Each block rebuilds its own small frame.",
    )
    written = []
    for stem, fig in (
        ("sw11_mcp_tool_groups", groups),
        ("sw11_signal_to_decision", chain),
    ):
        written.extend(save(fig, stem, out, formats=("png",)))
    return written


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    out.mkdir(parents=True, exist_ok=True)
    print("wrote", write_curves(out))
    for path in write_flows(out):
        print("wrote", path)


if __name__ == "__main__":
    main()
