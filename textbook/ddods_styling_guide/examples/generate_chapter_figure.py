#!/usr/bin/env python3
"""Copy-paste demo: a chapter author generates Style A figures (canonical).

Style B is shown last as an opt-in special case, not the default.

    python textbook/ddods_styling_guide/examples/generate_chapter_figure.py
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from textbook.ddods_styling_guide import (  # noqa: E402
    Style,
    flow_diagram,
    save,
    transformation,
    width_comparison,
)

OUT = Path("/tmp/ddods-chapter-demo")


def main() -> None:
    fig_a = flow_diagram(
        [
            {"label": "Proposal", "sub": "draft", "color": "amber"},
            {"label": "approve()", "sub": "human gate", "color": "lavender"},
            {"label": "execute", "sub": "mark_executed", "color": "mint"},
        ],
        title="Approve before execute",
        reject={"label": "reject()", "sub": "dead end", "color": "rose"},
        footnote="human approve gate  ·  proposal approved before it runs",
        # style=Style.A is the canonical default — omit it
    )
    save(fig_a, "chapter-approve-gate", OUT)

    fig_t = transformation(
        "train",
        {"label": "prep()", "sub": "learn stats", "color": "mint"},
        {"label": "blueprint", "sub": "leak-safe", "color": "mint"},
        title="prep learns",
        warning="never prep(test)",
    )
    save(fig_t, "chapter-prep", OUT)

    # Opt-in Style B — special-case comparison / code+visual hero only
    fig_b = width_comparison(
        title="Point vs conformal",
        subtitle="One number  ·  or a coverage band",
        style=Style.B,
        code={
            "filename": "conformal.py",
            "lines": ["fit.conformal_predict(data, alpha=0.05)"],
        },
    )
    save(fig_b, "chapter-point-vs-conformal", OUT)
    print("wrote figures under", OUT)


if __name__ == "__main__":
    main()
