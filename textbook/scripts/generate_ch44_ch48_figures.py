#!/usr/bin/env python3
"""Regenerate the Style A figures for Chapters 44 and 48 (MCP chain, search/host/check).

    python textbook/scripts/generate_ch44_ch48_figures.py [OUT_DIR]

Default OUT_DIR is textbook/textbook/images/style-a. Uses the canonical
flow_diagram() from textbook/ddods_styling_guide. Boxes name only things that
exist in the code base (no run_agent_tick, ScheduledAgentLoop or OperatorSession).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from textbook.ddods_styling_guide import flow_diagram, save  # noqa: E402

DEFAULT_OUT = REPO_ROOT / "textbook" / "textbook" / "images" / "style-a"


def build() -> dict:
    return {
        "sa_ch44_mcp_chain": flow_diagram(
            [
                {"label": "load", "sub": "profile_panel", "color": "blue"},
                {"label": "fit", "sub": "build_and_fit", "color": "amber"},
                {"label": "evaluate", "sub": "evaluate_model", "color": "lavender"},
            ],
            title="Host drives  ·  library executes",
            footnote="102 tools / 18 modules  ·  the host's approval prompt gates each call",
        ),
        "sa_ch48_four_layers": flow_diagram(
            [
                {"label": "search", "sub": "iterative_search", "color": "blue"},
                {"label": "host", "sub": "102 MCP tools", "color": "lavender"},
                {"label": "scheduled check", "sub": "your cron / CI", "color": "mint"},
            ],
            title="Search  ·  host  ·  your own check",
            footnote="None of these start a daemon  ·  you own cron and the approval click",
        ),
        "sa_ch48_agent_tick": flow_diagram(
            [
                {"label": "residuals", "sub": "group residuals", "color": "blue"},
                {"label": "threshold", "sub": "n_sigmas x MAD", "color": "amber"},
                {"label": "alert", "sub": "yours to send", "color": "mint"},
            ],
            title="One check  ·  you own cron",
            footnote="Plain pandas in a script your own scheduler runs  ·  the library ships no scheduler",
        ),
    }


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    for stem, fig in build().items():
        for p in save(fig, stem, out, formats=("png",)):
            print("wrote", p)


if __name__ == "__main__":
    main()
