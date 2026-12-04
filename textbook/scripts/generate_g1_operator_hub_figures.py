# Recovered 2026-12-03 from git history (snapshot 10065ec0, the version that
# produced the committed PNGs in #238) and re-pointed at the ayu dark theme.
# Rerun via textbook/scripts/regen_ddods_plots.sh (order matters).
"""Generate Wave G1 teaching figures: OperatorSession + Spatial Hub.

Original diagrams only — no invented Studio / Hub screenshots.
Palette and card helpers match Wave C / #184 (emerald / Material teal).
Writes PNG and SVG twins under textbook/textbook/images/.
"""

from __future__ import annotations

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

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
    RED,
    RED_BG,
    SLATE,
    TEAL,
    TEAL_BG,
    _arrow,
    _card,
    _new,
    _title,
)

OUT = os.path.join(_SCRIPT_DIR, "..", "textbook", "images")
os.makedirs(OUT, exist_ok=True)


def _save(fig, name):
    """Write PNG and SVG twins (same stem)."""
    stem = name[:-4] if name.endswith(".png") else name
    png_path = os.path.join(OUT, stem + ".png")
    svg_path = os.path.join(OUT, stem + ".svg")
    fig.savefig(png_path, dpi=160, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", png_path)
    print("wrote", svg_path)


def _note(ax, text, y=0.08):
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


def propose_approve_run():
    fig, ax = _new(13.4, 5.2)
    _title(ax, "Approve-gated run: propose → approve → run")
    steps = [
        ("1  Propose", "Proposal.new(kind, payload)\nadd_proposal()  ·  status=draft", BLUE_BG, BLUE),
        ("2  Approve", "session.approve(id)\napproved_proposal_id set", GREEN_BG, GREEN),
        ("3  Gate", "run_block_reason()\nNone  →  allowed", ORANGE_BG, ORANGE),
        ("4  Run", "POST /api/workflow/run\nmark_executed()  ·  job_id", TEAL_BG, TEAL),
    ]
    width, gap, left = 0.205, 0.035, 0.04
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.30, width, 0.48, bg, edge, title, sub, 12, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.54, x + width + gap, 0.54, color=TEAL)
    _card(
        ax,
        0.04,
        0.12,
        0.44,
        0.14,
        RED_BG,
        RED,
        "Blocked",
        "llm_wrapper draft  ·  require_approval with no approved id",
        10,
        8,
    )
    _card(
        ax,
        0.52,
        0.12,
        0.44,
        0.14,
        GRAY,
        SLATE,
        "Not a fourth frame",
        "transcript is operator_session.json  —  extract_outputs() stays 3 DFs",
        10,
        8,
    )
    _save(fig, "ch42_propose_approve_run.png")


def session_vs_search():
    fig, ax = _new(12.8, 5.0)
    _title(ax, "IterationState remembers search. OperatorSession records approval.")
    _card(
        ax,
        0.05,
        0.20,
        0.42,
        0.60,
        BLUE_BG,
        BLUE,
        "IterationState",
        "rounds · shortlist_ids · formulas_tried\nconvergence  ·  state_path=\nChapter 14  ·  iterative_search",
        13,
        8.5,
    )
    _card(
        ax,
        0.53,
        0.20,
        0.42,
        0.60,
        TEAL_BG,
        TEAL,
        "OperatorSession",
        "Proposal kinds · transcript\nrun_block_reason()  ·  JSON beside results\nChapter 42  ·  /api/operator/*",
        13,
        8.5,
    )
    _arrow(ax, 0.47, 0.50, 0.53, 0.50, color=MUTED)
    _note(ax, "A session may embed an IterationState. It never calls fit() and never imports an LLM or py_mcp.")
    _save(fig, "ch42_session_vs_search.png")


def hub_station_map():
    fig, ax = _new(13.6, 6.6)
    _title(ax, "Spatial Hub station map — four bands, thirteen stations")
    bands = [
        ("Workflow", GREEN, GREEN_BG, [("Data", "CSV / SQL ingest"), ("Build", "recipe · model · run")]),
        ("Explore", BLUE, BLUE_BG, [("Explore", "Server EDA")]),
        (
            "Models",
            ORANGE,
            ORANGE_BG,
            [("Models", "extract_outputs"), ("Compare", "side-by-side"), ("Leaderboard", "rank_results")],
        ),
        (
            "Analyze",
            PURPLE,
            PURPLE_BG,
            [
                ("Tuning", "WorkflowSet.tune_*"),
                ("Forecast", "forecast(horizon=)"),
                ("What-If", "/api/whatif"),
                ("Reconcile", "MinTrace / BottomUp"),
                ("Reports", "py_story"),
                ("Causal Studio", "CATE + balance"),
                ("Monitoring", "MAD-z snapshot"),
            ],
        ),
    ]
    x = 0.03
    widths = [0.20, 0.14, 0.26, 0.34]
    for (band, edge, bg, stations), w in zip(bands, widths):
        box = FancyBboxPatch(
            (x, 0.16),
            w,
            0.70,
            boxstyle="round,pad=0.008,rounding_size=0.018",
            linewidth=1.4,
            facecolor=bg,
            edgecolor=edge,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, 0.80, band, ha="center", va="center", fontsize=12, fontweight="bold", color=INK)
        for i, (name, sub) in enumerate(stations):
            yy = 0.72 - i * 0.075
            ax.text(x + 0.012, yy, name, ha="left", va="center", fontsize=9, fontweight="bold", color=INK)
            ax.text(x + w - 0.012, yy, sub, ha="right", va="center", fontsize=7.5, color=MUTED)
        x += w + 0.015
    _note(
        ax,
        "Default shell is /  —  not Classic /workflow/*. Forecast, Causal Studio, and Monitoring sit on Hub. Teaching diagram, not a product screenshot.",
    )
    _save(fig, "ch30_hub_station_map.png")


def hub_first_session():
    fig, ax = _new(13.4, 5.0)
    _title(ax, "First Hub session: Data → Build → Run → interrogate")
    steps = [
        ("1  Data", "CSV upload or\nPOST /api/data/ingest-sql", BLUE_BG, BLUE),
        ("2  Explore", "Server EDA\nprofile_panel · ACF/PACF", GREEN_BG, GREEN),
        ("3  Build + Run", "Overview Run workflow\nPOST /api/workflow/run", TEAL_BG, TEAL),
        ("4  What-If", "/api/whatif/predict\nscenario overlay", ORANGE_BG, ORANGE),
        ("5  Monitor", "build_monitoring_snapshot\nMAD-z  ·  no MLflow", PURPLE_BG, PURPLE),
    ]
    width, gap, left = 0.168, 0.022, 0.03
    for i, (title, sub, bg, edge) in enumerate(steps):
        x = left + i * (width + gap)
        _card(ax, x, 0.26, width, 0.50, bg, edge, title, sub, 11, 8)
        if i < len(steps) - 1:
            _arrow(ax, x + width, 0.51, x + width + gap, 0.51, color=TEAL)
    _note(ax, "Result stations stay dim until a jobId exists. Approve-gated runs: Chapter 42. Classic /workflow/* is opt-in.")
    _save(fig, "ch30_hub_first_session.png")


def main():
    propose_approve_run()
    session_vs_search()
    hub_station_map()
    hub_first_session()
    print("done")


if __name__ == "__main__":
    main()
