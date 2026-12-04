"""Portable DDODS course styling pack + native figure generator.

Style A is the canonical textbook default (finalized 2026-09-17; ayu dark
night-owl palette since 2026-12-03 by Helwyr55's decision).
Builders default to ``style=Style.A``. Style B is opt-in for special-case
gradient slides.

Import the high-level builders from here::

    from textbook.ddods_styling_guide import flow_diagram, save

    fig = flow_diagram(["prep", "bake", "fit"], title="Recipe path")
    save(fig, "recipe-path", out_dir="assets")

See ``graphics/ddods_figures.py`` for the full API and ``STYLE_A_CANON.md``
for the author one-pager. The SVG stdlib generators in
``graphics/diagram_generator.py`` remain available for notebooks that want
inline ``_repr_svg_`` without matplotlib.
"""

from .graphics.ddods_figures import (
    PALETTE,
    PREVIEW_STEMS,
    Canvas,
    FlowStep,
    Node,
    Panel,
    annotated_code_window,
    build_preview_figure,
    callout_stack,
    comparison,
    flow_diagram,
    interval_vs_point,
    page_density_mock,
    partition_bars,
    save,
    token_board,
    transformation,
    tune_plot,
    typography_specimen,
    width_comparison,
)
from .graphics.layout import LayoutEngine
from .graphics.plot_theme import COURSE_COLORS, apply_plot_theme
from .graphics.tokens import Palette, Style

__all__ = [
    "Style",
    "Palette",
    "PALETTE",
    "Canvas",
    "FlowStep",
    "Node",
    "Panel",
    "flow_diagram",
    "comparison",
    "partition_bars",
    "width_comparison",
    "interval_vs_point",
    "annotated_code_window",
    "transformation",
    "token_board",
    "typography_specimen",
    "callout_stack",
    "tune_plot",
    "page_density_mock",
    "save",
    "build_preview_figure",
    "PREVIEW_STEMS",
    "LayoutEngine",
    "apply_plot_theme",
    "COURSE_COLORS",
]
