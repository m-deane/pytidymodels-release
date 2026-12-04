#!/usr/bin/env python3
"""Re-render the "code output" figures whose printed chapter code still makes them.

    python textbook/scripts/generate_code_output_figures.py [OUT_DIR]

Written 2026-12-03 for the ayu-dark book refresh. The script runs each
chapter's printed ``python`` fences in order, exactly as a reader would, and
exports the figure object a fence returns (named below) to the image path the
chapter shows right after that fence. Only figures whose caption and text still
describe what the printed code draws are listed; the rest of the *_code_* images
stay as they are (see the PR that added this script for the reasons).
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import warnings
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
warnings.filterwarnings("ignore")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import plotly.io as pio  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
CHAPTERS = REPO / "textbook" / "textbook" / "chapters"
IMAGES = REPO / "textbook" / "textbook" / "images"

_AX = dict(gridcolor=ay.AYU_GRID, zerolinecolor=ay.AYU_BORDER, linecolor=ay.AYU_BORDER,
           tickfont=dict(color=ay.AYU_MUTED), title=dict(font=dict(color=ay.AYU_TEXT)))
_T = go.layout.Template()
_T.layout = dict(paper_bgcolor=ay.AYU_BG, plot_bgcolor=ay.AYU_PANEL, colorway=ay.CYCLE,
                 font=dict(color=ay.AYU_TEXT, family="Inter, DejaVu Sans, sans-serif"),
                 xaxis=_AX, yaxis=_AX, legend=dict(bgcolor="rgba(0,0,0,0)"),
                 polar=dict(bgcolor=ay.AYU_PANEL))
pio.templates["ayu"] = _T

# chapter stem -> {image name: variable holding the figure after the preceding fence}
TARGETS = {
    "18-explaining-models-and-predictions": {
        "ch18_code_shap_summary.png": "fig", "ch18_code_shap_waterfall.png": "fig_w",
        "ch18_code_complete_summary.png": "fig_summary", "ch18_code_complete_waterfall.png": "fig_waterfall"},
    "26-causal-inference": {
        "ch26_code_cate_distribution.png": "fig", "ch26_code_treatment_balance.png": "fig",
        "ch26_code_propensity_overlap.png": "fig"},
    "30-interactive-visualizations-and-dashboards": {
        "ch30_code_forecast_multi.png": "fig", "ch30_code_residuals_all.png": "fig",
        "ch30_code_acf.png": "fig_acf", "ch30_code_pacf.png": "fig_pacf",
        "ch30_code_model_comparison_bar.png": "fig", "ch30_code_decomposition.png": "fig"},
}


def _export(obj, path: Path):
    if isinstance(obj, go.Figure):
        obj.update_layout(template="plotly_dark+ayu", paper_bgcolor=ay.AYU_BG, plot_bgcolor=ay.AYU_PANEL,
                          font_color=ay.AYU_TEXT)
        obj.update_xaxes(gridcolor=ay.AYU_GRID, zerolinecolor=ay.AYU_BORDER, linecolor=ay.AYU_BORDER)
        obj.update_yaxes(gridcolor=ay.AYU_GRID, zerolinecolor=ay.AYU_BORDER, linecolor=ay.AYU_BORDER)
        h = obj.layout.height or 560
        obj.write_image(str(path), width=1200, height=max(int(h), 480), scale=1.5)
    else:  # matplotlib Figure (shap plots); the ayu savefig hook rethemes it
        fig = obj if hasattr(obj, "savefig") else plt.gcf()
        fig.savefig(path, dpi=150, bbox_inches="tight")


def run(stem: str, wanted: dict, out: Path, written: list):
    text = (CHAPTERS / f"{stem}.md").read_text()
    ns: dict = {"__name__": "__chapter__"}
    for m in re.finditer(r"```python\n(.*?)```|\(\.\./images/([\w\-]+\.png)\)", text, re.S):
        img = m.group(2)
        if img:
            if img in wanted:
                _export(ns[wanted[img]], out / img)
                written.append(img)
            continue
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                exec(compile(m.group(1), stem, "exec"), ns)
        except Exception:  # some fences need optional extras (econml, dash); later ones run alone
            pass
    plt.close("all")


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else IMAGES
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(REPO)
    written: list[str] = []
    for stem, wanted in TARGETS.items():
        run(stem, wanted, out, written)
    for w in written:
        print("wrote", out / w)
    missing = sorted({n for w in TARGETS.values() for n in w} - set(written))
    if missing:
        raise SystemExit(f"not written: {missing}")


if __name__ == "__main__":
    main()
