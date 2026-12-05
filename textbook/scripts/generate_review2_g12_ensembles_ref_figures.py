#!/usr/bin/env python3
"""Figures added in the second textbook review, group g12 (ensembles and reference chapters).

    python textbook/scripts/generate_review2_g12_ensembles_ref_figures.py
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"


def ch207_engines_per_model() -> Path:
    """Engines registered per model type, read from the live registry."""
    import py_parsnip  # noqa: F401  (registers every engine)
    from py_parsnip.engine_registry import ENGINE_REGISTRY

    by_model: dict[str, int] = {}
    for model_type, _engine in ENGINE_REGISTRY:
        by_model[model_type] = by_model.get(model_type, 0) + 1
    multi = sorted(((m, n) for m, n in by_model.items() if n > 1), key=lambda x: (x[1], x[0]))
    single = sum(1 for n in by_model.values() if n == 1)

    fig, ax = plt.subplots(figsize=(8, 5))
    names = [m for m, _ in multi]
    counts = [n for _, n in multi]
    ax.barh(names, counts, color=ay.CYCLE[1])
    for y, n in enumerate(counts):
        ax.text(n + 0.08, y, str(n), va="center", color=ay.AYU_TEXT)
    ax.set_xlabel("registered engines")
    ax.set_title(
        f"Model types with more than one engine ({len(multi)} of {len(by_model)}; "
        f"{single} have exactly one)"
    )
    ax.set_xlim(0, max(counts) + 1)
    out = IMAGES / "ch207_engines_per_model.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    for fn in (ch207_engines_per_model,):
        p = fn()
        print(p, p.exists())
