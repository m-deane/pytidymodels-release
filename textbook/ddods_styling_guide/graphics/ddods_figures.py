"""Native DDODS-style infographic generator.

Declarative figure specs → reproducible PNG/SVG. **Style A is canonical**
(whiteboard: soft wells, pastel dots, imperfect gray arrows; finalized
2026-09-17 as the textbook default). Style B remains available for
special-case purple→pink gradient slides (glass panels, white type,
traffic-light code).

Original py-tidymodels teaching graphics only. Inspired by the public Daily
Dose of Data Science visual language — no third-party artwork is copied.

Chapter authors should import builders from this module (or from
``textbook.ddods_styling_guide``) and never touch matplotlib primitives.
Builders default to ``style=Style.A``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Rectangle,
    RegularPolygon,
)

from . import ayu_dark as _ayu_dark
from .icons import draw_icon
from .layout import (
    CAPTION_BAND_TOP,
    MIN_GUTTER_PX,
    TITLE_BAND_BOTTOM,
    LayoutEngine,
    wrap_body,
    wrap_label,
)
from .plot_theme import COURSE_COLORS, apply_plot_theme

_ayu_dark.install_savefig_hook()  # ayu night-owl default since 2026-12-03
from .tokens import (
    THEME,
    ACCENT_BLUE,
    ACCENT_GREEN,
    ACCENT_ORANGE,
    ACCENT_PURPLE,
    ACCENT_RED,
    ARROW_GRAY,
    BG_AMBER,
    BG_BLUE,
    BG_CODE,
    BG_LAVENDER,
    BG_MINT,
    BG_PAPER,
    BG_ROSE,
    BG_SIDEBAR,
    BORDER,
    DATA_BLUE,
    DPI,
    DOTS,
    FIG_W,
    FONT_BODY,
    FONT_CODE,
    FONT_HEADING,
    GOLD,
    ICON_STROKE,
    MAX_PX,
    PALETTE,
    PINK_SOFT,
    SHADOW_MAX_ALPHA,
    STYLE_B_PINK,
    STYLE_B_PURPLE,
    STROKE_HAIRLINE,
    STROKE_MED,
    TEXT_HEADING,
    TEXT_MUTED,
    TEXT_ON_DARK,
    TEXT_PRIMARY,
    WHITE,
    Palette,
    Style,
    resolve_bar_color,
    resolve_section,
)

try:
    from PIL import Image
except ImportError:  # pragma: no cover - optional resize helper
    Image = None

__all__ = [
    "Style",
    "Palette",
    "PALETTE",
    "Canvas",
    "FlowStep",
    "Panel",
    "Node",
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
]


# ---------------------------------------------------------------------------
# Spec types (dicts are also accepted)
# ---------------------------------------------------------------------------


@dataclass
class FlowStep:
    label: str
    sub: str = ""
    color: str = "mint"
    kind: str = "card"  # card | data | hex
    icon: str = ""


@dataclass
class Node:
    label: str
    sub: str = ""
    color: str = "mint"
    kind: str = "card"
    icon: str = ""


@dataclass
class Panel:
    title: str
    kicker: str = ""
    body: str = ""
    items: list[str] = field(default_factory=list)
    visual: str = "none"  # none | point | band | dots | items | bars | fanout | chain
    api: str = ""
    footer: str = ""
    bars: list = field(default_factory=list)
    color: str = ""


def _as_step(item) -> FlowStep:
    if isinstance(item, FlowStep):
        return item
    if isinstance(item, Node):
        return FlowStep(item.label, item.sub, item.color, item.kind, item.icon)
    if isinstance(item, str):
        return FlowStep(item)
    if isinstance(item, Mapping):
        return FlowStep(
            label=item.get("label") or item.get("title") or "",
            sub=item.get("sub") or item.get("sublabel") or "",
            color=item.get("color") or item.get("fill") or "mint",
            kind=item.get("kind") or "card",
            icon=item.get("icon") or "",
        )
    raise TypeError(f"Cannot coerce {type(item)!r} to FlowStep")


def _as_node(item) -> Node:
    if isinstance(item, Node):
        return item
    if isinstance(item, FlowStep):
        return Node(item.label, item.sub, item.color, item.kind, item.icon)
    if isinstance(item, str):
        return Node(item)
    if isinstance(item, Mapping):
        return Node(
            label=item.get("label") or item.get("title") or "",
            sub=item.get("sub") or item.get("sublabel") or "",
            color=item.get("color") or item.get("fill") or "mint",
            kind=item.get("kind") or "card",
            icon=item.get("icon") or "",
        )
    raise TypeError(f"Cannot coerce {type(item)!r} to Node")


def _as_panel(item) -> Panel:
    if isinstance(item, Panel):
        return item
    if isinstance(item, str):
        return Panel(title=item)
    if isinstance(item, Mapping):
        return Panel(
            title=item.get("title") or item.get("label") or "",
            kicker=item.get("kicker") or item.get("subtitle") or "",
            body=item.get("body") or item.get("text") or "",
            items=list(item.get("items") or []),
            visual=item.get("visual") or ("bars" if item.get("bars") else "none"),
            api=item.get("api") or "",
            footer=item.get("footer") or "",
            bars=list(item.get("bars") or []),
            color=item.get("color") or "",
        )
    raise TypeError(f"Cannot coerce {type(item)!r} to Panel")


def _cycle_colors(n: int, colors: Sequence[str] | None) -> list[str]:
    default = ["mint", "amber", "blue", "lavender", "rose", "gray"]
    if not colors:
        return [default[i % len(default)] for i in range(n)]
    out = list(colors)
    while len(out) < n:
        out.append(default[len(out) % len(default)])
    return out


# ---------------------------------------------------------------------------
# Canvas — editorial primitives (no raw Rectangle wells)
# ---------------------------------------------------------------------------


class Canvas:
    """Normalized 0–1 drawing surface with DDODS primitives."""

    def __init__(self, height: float = 5.0, style: Style | str = Style.A, facecolor: str | None = None):
        self.style = Style.parse(style)
        if facecolor is None:
            facecolor = STYLE_B_PURPLE if self.style is Style.B else BG_PAPER
        self.fig, self.ax = plt.subplots(figsize=(FIG_W, height), dpi=DPI)
        self.ax.set_xlim(0, 1)
        self.ax.set_ylim(0, 1)
        self.ax.axis("off")
        self.fig.patch.set_facecolor(facecolor)
        self.ax.set_facecolor(facecolor)
        self.ax.set_aspect("auto")
        self.layout = LayoutEngine(fig_w_in=FIG_W, fig_h_in=height, dpi=DPI)
        if self.style is Style.B:
            self.style_b_bg()
        elif facecolor in (BG_PAPER, PALETTE.paper, PALETTE.warm):
            self.paper_grain()

    def paper_grain(self, seed: int = 11) -> None:
        if THEME == "ayu-dark":  # no warm paper grain on the navy page
            return
        rng = np.random.default_rng(seed)
        grain = 0.985 + 0.03 * rng.random((140, 240))
        self.ax.imshow(
            grain,
            extent=[0, 1, 0, 1],
            cmap="YlOrBr",
            vmin=0.92,
            vmax=1.08,
            aspect="auto",
            zorder=0,
            alpha=0.07,
            interpolation="bilinear",
        )

    def style_b_bg(self) -> None:
        xx, yy = np.meshgrid(np.linspace(0, 1, 360), np.linspace(0, 1, 220))
        t = np.clip(0.62 * xx + 0.38 * (1.0 - yy), 0, 1)
        cmap = LinearSegmentedColormap.from_list("ddods_b", [STYLE_B_PURPLE, "#C2185B", STYLE_B_PINK])
        self.ax.imshow(t, extent=[0, 1, 0, 1], aspect="auto", cmap=cmap, zorder=0, interpolation="bilinear")

    def card(
        self,
        x,
        y,
        w,
        h,
        fc=WHITE,
        ec=BORDER,
        lw=1.15,
        radius=0.034,
        z=2,
        shadow=True,
        alpha=None,
        frost=None,
        track=True,
        label: str = "",
    ):
        """Soft well: layered shadow + fill + optional frost highlight."""
        if frost is None:
            frost = self.style is Style.A
        if shadow:
            # Three stacked translucent drops — paper-like depth, not a hard box.
            # Soft shadows stay ≤ SHADOW_MAX_ALPHA (0.06).
            for dx, dy, shade in (
                (0.012, -0.018, 0.025),
                (0.007, -0.011, 0.040),
                (0.003, -0.006, min(0.055, SHADOW_MAX_ALPHA)),
            ):
                self.ax.add_patch(
                    FancyBboxPatch(
                        (x + dx, y + dy),
                        w,
                        h,
                        boxstyle=f"round,pad=0.003,rounding_size={radius}",
                        linewidth=0,
                        facecolor=(0.14, 0.13, 0.16, shade),
                        edgecolor="none",
                        zorder=max(z - 1, 0),
                        mutation_aspect=1.0,
                    )
                )
        kwargs = dict(
            boxstyle=f"round,pad=0.003,rounding_size={radius}",
            linewidth=lw,
            facecolor=fc,
            edgecolor=ec,
            zorder=z,
            mutation_aspect=1.0,
            joinstyle="round",
        )
        if alpha is not None:
            kwargs["alpha"] = alpha
        patch = FancyBboxPatch((x, y), w, h, **kwargs)
        self.ax.add_patch(patch)
        if frost and self.style is Style.A:
            self.ax.add_patch(
                FancyBboxPatch(
                    (x + 0.006, y + h * 0.55),
                    max(w - 0.012, 0.01),
                    max(h * 0.38, 0.01),
                    boxstyle=f"round,pad=0.002,rounding_size={radius * 0.7}",
                    linewidth=0,
                    facecolor=(1.0, 1.0, 1.0, 0.22),
                    edgecolor="none",
                    zorder=z + 0.2,
                    mutation_aspect=1.0,
                )
            )
            self.ax.plot(
                [x + 0.018, x + w - 0.018],
                [y + h - 0.012, y + h - 0.010],
                color=WHITE,
                lw=1.15,
                alpha=0.55,
                solid_capstyle="round",
                zorder=z + 0.4,
            )
        if track:
            self.layout.reserve_shape(x, y, w, h, label=label)
        return patch

    def well(
        self,
        x,
        y,
        w,
        h,
        color: str = "mint",
        title: str = "",
        sub: str = "",
        kind: str = "card",
        radius: float = 0.04,
        title_size: float = 12,
        seed: int = 2,
        icon: str | None = None,
    ):
        """Pastel well with optional data-dot cluster, hex glyph, or icon slot."""
        if color in ("white", "paper"):
            fc, ec = WHITE, STROKE_MED if kind == "data" else STROKE_HAIRLINE
        else:
            sw = resolve_section(color)
            fc, ec = sw["bg"], STROKE_HAIRLINE
            if kind == "data" and color in ("blue", "data"):
                fc, ec = WHITE, STROKE_MED
        self.card(x, y, w, h, fc, ec, lw=1.15, radius=radius, label=title or kind)
        cx, cy = x + w / 2, y + h / 2
        if kind == "data":
            self.dot_cluster(cx, y + h * 0.62, n=9, seed=seed, spread=min(0.028, w * 0.13))
            if title:
                self.label(cx, y + h * 0.22, wrap_label(title, 14), size=10, reflow=False)
        elif kind == "hex":
            self.ax.add_patch(
                RegularPolygon(
                    (x + w * 0.28, cy + 0.01),
                    6,
                    radius=min(w, h) * 0.18,
                    facecolor=WHITE,
                    edgecolor=STROKE_MED,
                    lw=1.15,
                    zorder=4,
                )
            )
            if title:
                self.label(x + w * 0.68, cy + 0.03, wrap_label(title, 14), size=title_size, family=FONT_HEADING, reflow=False)
            if sub:
                self.label(x + w * 0.68, cy - 0.05, wrap_label(sub, 16), size=8, weight="regular", reflow=False)
        else:
            title_x = cx
            if icon:
                icon_r = min(w, h) * 0.16
                ix = x + 0.045 + icon_r
                self.ax.add_patch(
                    Circle(
                        (ix, cy + (0.02 if sub else 0.0)),
                        icon_r * 1.15,
                        facecolor=WHITE,
                        edgecolor=STROKE_MED,
                        lw=1.0,
                        zorder=5,
                        alpha=0.92,
                    )
                )
                draw_icon(
                    self.ax,
                    icon,
                    ix,
                    cy + (0.02 if sub else 0.0),
                    icon_r * 1.55,
                    ICON_STROKE,
                    z=6,
                    lw=1.1,
                )
                title_x = x + w * 0.58
            if title:
                self.label(title_x, cy + (0.04 if sub else 0.0), wrap_label(title, 16), size=title_size, family=FONT_HEADING, reflow=False)
            if sub:
                self.label(title_x, cy - 0.05, wrap_label(sub, 18), size=8.2, weight="regular", reflow=False)
        return (cx, cy)

    def glass(self, x, y, w, h, radius=0.036, z=2):
        face = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.003,rounding_size={radius}",
            linewidth=0,
            facecolor="white",
            edgecolor="none",
            alpha=0.14,
            zorder=z,
            mutation_aspect=1.0,
        )
        edge = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle=f"round,pad=0.003,rounding_size={radius}",
            linewidth=1.25,
            facecolor="none",
            edgecolor="white",
            alpha=0.55,
            zorder=z + 1,
            mutation_aspect=1.0,
            joinstyle="round",
        )
        self.ax.add_patch(face)
        self.ax.add_patch(edge)
        return face

    def label(
        self,
        x,
        y,
        text,
        *,
        size=10,
        color=TEXT_HEADING,
        weight="bold",
        ha="center",
        va="center",
        z=5,
        family=None,
        style="normal",
        kind="text",
        reflow=True,
    ):
        raw = "" if text is None else str(text)
        if not raw.strip():
            return None
        box = self.layout.place_text(x, y, raw, size=size, ha=ha, va=va, kind=kind, reflow=reflow)
        if ha == "left":
            tx = box.x0
        elif ha == "right":
            tx = box.x1
        else:
            tx = box.cx
        if va == "bottom":
            ty = box.y0
        elif va == "top":
            ty = box.y1
        else:
            ty = box.cy
        self.ax.text(
            tx,
            ty,
            raw,
            fontsize=size,
            fontfamily=family or FONT_BODY,
            fontweight=weight,
            color=color,
            ha=ha,
            va=va,
            zorder=z,
            fontstyle=style,
        )
        return box

    def title(self, text, y=0.935, size=18, sub=None):
        raw = "" if text is None else str(text)
        if not raw.strip():
            return
        band_floor = min(y - 0.055, TITLE_BAND_BOTTOM)
        if sub:
            band_floor = min(band_floor, y - 0.095)
        self.layout.reserve_title_band(band_floor)
        if self.style is Style.B:
            t = self.ax.text(
                0.50,
                y,
                raw,
                fontsize=size,
                fontfamily=FONT_HEADING,
                fontweight="bold",
                color=TEXT_ON_DARK,
                ha="center",
                va="center",
                zorder=4,
            )
            t.set_path_effects([patheffects.withStroke(linewidth=0.4, foreground="#4A148C")])
            self.layout.place_text(0.50, y, raw, size=size, kind="title", reflow=False)
            if sub:
                self.label(0.50, y - 0.065, sub, size=8.4, weight="regular", color=PINK_SOFT, kind="title", reflow=False)
        else:
            self.ax.text(
                0.50,
                y,
                raw,
                fontsize=size,
                fontfamily=FONT_HEADING,
                fontweight="bold",
                color=TEXT_HEADING,
                ha="center",
                va="center",
                zorder=4,
            )
            self.layout.place_text(0.50, y, raw, size=size, kind="title", reflow=False)
            self.ax.plot(
                [0.34, 0.66],
                [y - 0.042, y - 0.036],
                color=STROKE_MED,
                lw=1.05,
                solid_capstyle="round",
                zorder=4,
            )
            self.ax.plot(
                [0.37, 0.63],
                [y - 0.050, y - 0.046],
                color=STROKE_HAIRLINE,
                lw=0.55,
                alpha=0.70,
                solid_capstyle="round",
                zorder=4,
            )
            if sub:
                self.label(0.50, y - 0.068, sub, size=8.4, weight="regular", color=TEXT_MUTED, kind="title", reflow=False)

    def arrow(self, x1, y1, x2, y2, color=ARROW_GRAY, rad=0.12, lw=1.35, scale=12, z=6, label: str = ""):
        self.layout.reserve_arrow_lane(x1, y1, x2, y2)
        self.ax.add_patch(
            FancyArrowPatch(
                (x1, y1),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=scale,
                lw=lw,
                color=color,
                connectionstyle=f"arc3,rad={rad}",
                shrinkA=1.5,
                shrinkB=1.5,
                zorder=z,
                capstyle="round",
                joinstyle="round",
            )
        )
        if label:
            mx, my = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            dx, dy = x2 - x1, y2 - y1
            # Offset into a clear lane (perpendicular), never onto the stroke.
            lane = 0.028 if abs(dx) >= abs(dy) else 0.022
            self.label(
                mx,
                my + lane,
                wrap_label(label, 14),
                size=6.6,
                weight="regular",
                color=color if self.style is Style.A else TEXT_ON_DARK,
            )

    def dot_cluster(self, cx, cy, n=8, seed=0, spread=0.028, r0=0.011, z=4):
        rng = np.random.default_rng(seed)
        for i in range(n):
            dx, dy = rng.normal(0, spread, 2)
            r = r0 * rng.uniform(0.75, 1.25)
            self.ax.add_patch(
                Circle(
                    (cx + dx, cy + dy),
                    r,
                    facecolor=DOTS[i % len(DOTS)],
                    edgecolor=WHITE,
                    linewidth=0.7,
                    zorder=z,
                    alpha=0.96,
                )
            )

    def code_window(self, x, y, w, h, filename, lines, *, dark=True, z=3):
        body = BG_CODE if dark else "#1a1528"
        self.card(x, y, w, h, body, "#3a3a55", lw=0.9, radius=0.028, z=z, shadow=True)
        for i, c in enumerate(("#ff5f57", "#ffbd2e", "#28ca41")):
            self.ax.add_patch(
                Circle((x + 0.028 + i * 0.028, y + h - 0.032), 0.0095, facecolor=c, edgecolor="none", zorder=z + 2)
            )
        self.ax.text(
            x + 0.12,
            y + h - 0.032,
            filename,
            fontsize=7.4,
            fontfamily=FONT_CODE,
            color="#a0a0b0",
            va="center",
            zorder=z + 2,
        )
        y0 = y + h - 0.078
        for i, line in enumerate(lines):
            yy = y0 - i * 0.042
            self.ax.text(
                x + 0.018,
                yy,
                f"{i + 1:>2}",
                fontsize=6.4,
                fontfamily=FONT_CODE,
                color="#555566",
                va="center",
                zorder=z + 2,
            )
            self.ax.text(
                x + 0.055,
                yy,
                line,
                fontsize=6.6,
                fontfamily=FONT_CODE,
                color="#cdd6f4",
                va="center",
                zorder=z + 2,
            )
        return y0

    def pill(self, x, y, w, h, text, *, fc=WHITE, ec=BORDER, color=TEXT_HEADING, size=7.0, z=7):
        self.card(x, y, w, h, fc, ec, lw=0.9, radius=0.05, z=z, shadow=True)
        self.ax.text(
            x + w / 2,
            y + h / 2,
            text,
            fontsize=size,
            fontfamily=FONT_BODY,
            color=color,
            ha="center",
            va="center",
            zorder=z + 1,
        )

    def partition_bar(self, x, y, w, h, segments, z=4):
        cursor = x
        for frac, color in segments:
            sw = w * frac
            self.ax.add_patch(
                FancyBboxPatch(
                    (cursor, y),
                    max(sw - 0.004, 0.004),
                    h,
                    boxstyle="round,pad=0.001,rounding_size=0.012",
                    linewidth=0,
                    facecolor=resolve_bar_color(color),
                    edgecolor="none",
                    zorder=z,
                    mutation_aspect=1.0,
                )
            )
            cursor += sw

    def warning(self, text, y=0.035, x=0.18, w=0.64, h=0.075):
        self.layout.reserve_caption_band(y + h + 0.01)
        self.card(x, y, w, h, BG_ROSE, STROKE_MED, lw=1.15, radius=0.03, shadow=True)
        draw_icon(self.ax, "warning", x + 0.028, y + h / 2, 0.034, ICON_STROKE, z=6, lw=1.1)
        self.label(
            x + w / 2 + 0.012,
            y + h / 2,
            wrap_label(text, 42),
            size=8.0,
            weight="regular",
            kind="caption",
            reflow=False,
        )

    def callout_card(self, x, y, w, h, title: str, body: str, bg: str, accent: str) -> None:
        """One semantic pastel card: icon slot, title, wrapped body, 10px gutters."""
        gutter = MIN_GUTTER_PX / (FIG_W * DPI)
        self.card(x, y, w, h, bg, STROKE_HAIRLINE, lw=1.15, radius=0.028, shadow=True, label=title)
        self.ax.add_patch(
            Rectangle((x, y + 0.012), 0.010, h - 0.024, facecolor=accent, edgecolor="none", zorder=4)
        )
        icon_cx = x + gutter + 0.038
        icon_cy = y + h - 0.042
        self.ax.add_patch(
            Circle((icon_cx, icon_cy), 0.022, facecolor=WHITE, edgecolor=STROKE_MED, lw=1.0, zorder=5, alpha=0.95)
        )
        draw_icon(self.ax, title, icon_cx, icon_cy, 0.032, ICON_STROKE, z=6, lw=1.1)
        self.label(
            x + gutter + 0.070,
            icon_cy,
            title,
            size=11,
            family=FONT_HEADING,
            ha="left",
            kind="text",
            reflow=False,
        )
        wrapped = wrap_body(body, max_chars=70)
        self.label(
            x + gutter + 0.070,
            y + h * 0.36,
            wrapped,
            size=8.0,
            weight="regular",
            ha="left",
            va="center",
            color=TEXT_PRIMARY,
            reflow=False,
        )


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------


def _figure_of(fig) -> Figure:
    if isinstance(fig, Canvas):
        return fig.fig
    if isinstance(fig, Figure):
        return fig
    raise TypeError("save() expects a matplotlib Figure or Canvas")


def save(
    fig,
    path_stem: str,
    out_dir,
    formats: Sequence[str] = ("png", "svg"),
    max_width_px: int = MAX_PX,
    close: bool = True,
) -> list[Path]:
    """Write PNG/SVG twins and cap raster width at *max_width_px* (default 800)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    figure = _figure_of(fig)
    written: list[Path] = []
    stem = Path(path_stem).stem
    for fmt in formats:
        dest = out / f"{stem}.{fmt}"
        figure.savefig(
            dest,
            dpi=DPI if fmt == "png" else figure.dpi,
            bbox_inches="tight",
            facecolor=figure.get_facecolor(),
            pad_inches=0.10,
        )
        if fmt == "png":
            _cap_png_width(dest, max_width_px)
        written.append(dest)
    if close:
        plt.close(figure)
    return written


def _cap_png_width(path: Path, max_px: int = MAX_PX) -> None:
    if Image is None:
        return
    with Image.open(path) as im:
        if im.width <= max_px:
            return
        h = int(round(im.height * (max_px / im.width)))
        resized = im.resize((max_px, h), Image.Resampling.LANCZOS)
        resized.save(path)


# ---------------------------------------------------------------------------
# High-level builders
# ---------------------------------------------------------------------------


def flow_diagram(
    steps: Sequence,
    title: str,
    style: Style | str = Style.A,
    *,
    colors: Sequence[str] | None = None,
    orientation: str = "horizontal",
    sources: Sequence | None = None,
    reject=None,
    footnote: str | None = None,
    height: float | None = None,
) -> Figure:
    """Left→right (or top→bottom) algorithm / approve-gate flow.

    Defaults to Style A (canonical whiteboard). ``steps`` are strings or
    ``{label, sub, color, kind}``. Optional ``sources`` merge into the first
    step (recipe + spec → workflow). Optional ``reject`` is a coral dead-end
    under the gate step.
    """
    style = Style.parse(style)
    parsed = [_as_step(s) for s in steps]
    n = len(parsed)
    if not n:
        raise ValueError("flow_diagram() needs at least one step")
    color_cycle = _cycle_colors(n, colors)
    for i, step in enumerate(parsed):
        if step.color == "mint" and colors:
            step.color = color_cycle[i]
        elif step.color == "mint" and not any(
            isinstance(s, Mapping) and "color" in s for s in steps
        ) and not any(isinstance(s, (FlowStep, Node)) for s in steps):
            step.color = color_cycle[i]

    srcs = [_as_step(s) for s in (sources or [])]
    rej = _as_step(reject) if reject is not None else None
    if height is None:
        height = 5.1 if srcs or rej or orientation == "vertical" else 4.55

    c = Canvas(height=height, style=style)
    c.title(title, y=0.93, size=17.5)

    ink = TEXT_ON_DARK if style is Style.B else TEXT_HEADING
    arrow_c = TEXT_ON_DARK if style is Style.B else ARROW_GRAY
    good_c = ARROW_GRAY if style is Style.A else TEXT_ON_DARK
    bad_c = STROKE_MED if style is Style.A else PINK_SOFT

    def _box(step: FlowStep, x, y, w, h, seed=2):
        if style is Style.B:
            c.glass(x, y, w, h, radius=0.04)
            c.label(x + w / 2, y + h * 0.62, step.label, size=12, family=FONT_HEADING, color=ink)
            if step.sub:
                c.label(x + w / 2, y + h * 0.32, step.sub, size=8, weight="regular", color=GOLD)
        else:
            c.well(
                x,
                y,
                w,
                h,
                color=step.color,
                title=step.label,
                sub=step.sub,
                kind=step.kind,
                seed=seed,
                icon=step.icon or None,
            )

    if orientation == "vertical":
        box_h = 0.14
        gap = 0.055
        top = 0.72
        x, w = 0.28, 0.44
        centers = []
        for i, step in enumerate(parsed):
            y = top - i * (box_h + gap)
            _box(step, x, y, w, box_h, seed=4 + i)
            centers.append((0.50, y + box_h / 2))
            if i:
                c.arrow(0.50, centers[i - 1][1] - box_h / 2, 0.50, y + box_h, arrow_c, rad=0.08)
    else:
        margin = 0.04
        usable = 1.0 - 2 * margin
        w = min(0.28, (usable - 0.04 * (n - 1)) / n)
        gap = (usable - n * w) / max(n - 1, 1)
        y = 0.46 if (srcs or rej) else 0.38
        h = 0.26 if not srcs else 0.24
        if srcs:
            # Top row = ingredients; bottom row = combined bundle → next steps.
            nsrc = len(srcs)
            sw = 0.32
            src_gap = 0.08
            span = nsrc * sw + (nsrc - 1) * src_gap
            sx0 = max(0.08, 0.50 - span / 2)
            src_y, src_h = 0.55, 0.24
            src_centers = []
            for i, src in enumerate(srcs):
                sx = sx0 + i * (sw + src_gap)
                _box(src, sx, src_y, sw, src_h, seed=11 + i)
                src_centers.append((sx + sw / 2, src_y))
            first_w, first_x = 0.44, 0.28
            step_y, step_h = 0.18, 0.22
            _box(parsed[0], first_x, step_y, first_w, step_h, seed=4)
            for i, (cx, _) in enumerate(src_centers):
                c.arrow(
                    cx,
                    src_y,
                    first_x + first_w / 2 + (i - (nsrc - 1) / 2) * 0.10,
                    step_y + step_h,
                    arrow_c,
                    rad=0.18 if i == 0 else -0.18,
                )
            if n >= 2:
                rest_w, rest_x = 0.16, 0.78
                _box(parsed[1], rest_x, step_y, rest_w, step_h, seed=5)
                c.arrow(first_x + first_w, step_y + step_h / 2, rest_x, step_y + step_h / 2, good_c if style is Style.A else arrow_c, rad=0.0)
                cursor_x = rest_x + rest_w
                for j, step in enumerate(parsed[2:]):
                    extra_w = 0.14
                    extra_x = min(cursor_x + 0.03, 0.84)
                    _box(step, extra_x, step_y, extra_w, step_h, seed=6 + j)
                    c.arrow(cursor_x, step_y + step_h / 2, extra_x, step_y + step_h / 2, arrow_c, rad=0.0)
                    cursor_x = extra_x + extra_w
            xs = [first_x] + ([0.78] if n >= 2 else [])
            w, y, h = first_w, step_y, step_h
        else:
            xs = [margin + i * (w + gap) for i in range(n)]
            for i, step in enumerate(parsed):
                _box(step, xs[i], y, w, h, seed=4 + i)
            for i in range(n - 1):
                color = good_c if i == n - 2 and n >= 2 else arrow_c
                c.arrow(xs[i] + w, y + h / 2, xs[i + 1], y + h / 2, color, rad=0.08 if i % 2 == 0 else -0.06)

        if rej is not None:
            gate_i = 1 if n >= 3 else n // 2
            gx = xs[gate_i] + w / 2 - 0.11
            if style is Style.B:
                c.glass(gx, 0.12, 0.22, 0.16, radius=0.04)
                c.label(gx + 0.11, 0.22, rej.label, size=11, family=FONT_HEADING, color=ink)
                if rej.sub:
                    c.label(gx + 0.11, 0.155, rej.sub, size=7.6, weight="regular", color=PINK_SOFT)
            else:
                c.well(
                    gx,
                    0.10,
                    0.22,
                    0.18,
                    color=rej.color or "rose",
                    title=rej.label,
                    sub=rej.sub,
                    icon=rej.icon or "warning",
                )
            c.arrow(xs[gate_i] + w / 2, y, gx + 0.11, 0.29 if style is Style.A else 0.29, bad_c, rad=0.10)

    if footnote:
        c.layout.reserve_caption_band()
        c.label(
            0.50,
            0.035,
            footnote,
            size=7.8,
            weight="regular",
            color=PINK_SOFT if style is Style.B else TEXT_MUTED,
            style="italic",
            kind="caption",
            reflow=False,
        )
    return c.fig


def comparison(
    panels: Sequence,
    title: str,
    style: Style | str = Style.A,
    *,
    subtitle: str | None = None,
    footnote: str | None = None,
    height: float | None = None,
) -> Figure:
    """Side-by-side concept comparison.

    Defaults to Style A (canonical whiteboard column wash). Pass
    ``style=Style.B`` for special-case gradient glass panels.
    """
    style = Style.parse(style)
    parsed = [_as_panel(p) for p in panels]
    if not parsed:
        raise ValueError("comparison() needs at least one panel")
    n = len(parsed)
    height = height or (5.4 if any(p.visual in {"fanout", "chain"} for p in parsed) else 5.2)
    c = Canvas(height=height, style=style)
    c.title(title, y=0.935, size=16.5 if n >= 3 else 17.5, sub=subtitle)

    margin = 0.035
    gap = 0.03
    usable = 1.0 - 2 * margin - gap * (n - 1)
    pw = usable / n
    y, ph = 0.12, 0.68
    ink = TEXT_ON_DARK if style is Style.B else TEXT_HEADING

    washes = (BG_BLUE, BG_AMBER, BG_LAVENDER, BG_MINT)
    for i, panel in enumerate(parsed):
        x = margin + i * (pw + gap)
        if style is Style.B:
            c.glass(x, y, pw, ph, radius=0.04)
        else:
            c.ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    pw,
                    ph,
                    boxstyle="round,pad=0.004,rounding_size=0.04",
                    linewidth=0,
                    facecolor=washes[i % len(washes)],
                    alpha=0.30,
                    zorder=1,
                    mutation_aspect=1.0,
                )
            )
        c.label(x + pw / 2, y + ph - 0.07, panel.title, size=12.5, family=FONT_HEADING, color=ink)
        if panel.kicker:
            c.label(
                x + pw / 2,
                y + ph - 0.13,
                panel.kicker,
                size=8,
                weight="regular",
                color=GOLD if style is Style.B else TEXT_MUTED,
            )
        if panel.api:
            c.label(
                x + pw / 2,
                y + ph - 0.185,
                panel.api,
                size=7.0,
                weight="regular",
                family=FONT_CODE,
                color=DATA_BLUE if style is Style.B else ACCENT_BLUE,
            )
        _draw_panel_visual(c, panel, x, y, pw, ph, style)
        if panel.body:
            c.label(
                x + pw / 2,
                y + 0.10,
                panel.body,
                size=8.2,
                weight="regular",
                color=ink,
            )
        if panel.footer:
            c.label(
                x + pw / 2,
                y + 0.035,
                panel.footer,
                size=6.6,
                weight="regular",
                family=FONT_CODE,
                color=PINK_SOFT if style is Style.B else TEXT_MUTED,
            )
        if i < n - 1:
            c.arrow(x + pw, y + ph / 2, x + pw + gap, y + ph / 2, TEXT_ON_DARK if style is Style.B else ARROW_GRAY, rad=0.0, lw=1.2, scale=10)

    if footnote:
        c.label(
            0.50,
            0.045,
            footnote,
            size=7.4,
            weight="regular",
            color=PINK_SOFT if style is Style.B else TEXT_MUTED,
        )
    return c.fig


def _draw_panel_visual(c: Canvas, panel: Panel, x, y, pw, ph, style: Style) -> None:
    visual = panel.visual
    if visual == "items" or (panel.items and visual == "none"):
        top = y + ph - 0.26
        for j, item in enumerate(panel.items[:6]):
            c.label(
                x + 0.04,
                top - j * 0.07,
                f"•  {item}",
                size=8,
                weight="regular",
                ha="left",
                color=TEXT_ON_DARK if style is Style.B else TEXT_PRIMARY,
            )
        return
    if visual == "bars" and panel.bars:
        for j, segs in enumerate(panel.bars[:4]):
            c.partition_bar(x + 0.03, y + ph - 0.28 - j * 0.075, pw - 0.06, 0.048, segs)
        return
    if visual == "point":
        c.ax.add_patch(Circle((x + pw / 2, y + ph * 0.42), 0.048, facecolor=WHITE, edgecolor=STROKE_MED, lw=1.35, zorder=6))
        c.label(x + pw / 2, y + ph * 0.42, "ŷ", size=14, family=FONT_HEADING, color=TEXT_HEADING, z=7)
        return
    if visual == "band":
        c.ax.add_patch(
            FancyBboxPatch(
                (x + 0.06, y + ph * 0.34),
                pw - 0.12,
                0.12,
                boxstyle="round,pad=0.002,rounding_size=0.04",
                linewidth=0,
                facecolor=DATA_BLUE,
                alpha=0.55,
                zorder=4,
                mutation_aspect=1.0,
            )
        )
        mid_y = y + ph * 0.40
        c.ax.plot([x + 0.08, x + pw - 0.08], [mid_y, mid_y], color=TEXT_ON_DARK, lw=1.6, solid_capstyle="round", zorder=5)
        c.ax.add_patch(Circle((x + pw / 2, mid_y), 0.018, facecolor=TEXT_ON_DARK, edgecolor="none", zorder=6))
        rng = np.random.default_rng(8)
        for xv in np.linspace(x + 0.08, x + pw - 0.08, 7):
            tick_h = 0.018 + 0.03 * abs(rng.normal())
            c.ax.plot([xv, xv], [mid_y - tick_h, mid_y + tick_h], color=TEXT_ON_DARK, lw=1.15, alpha=0.75, solid_capstyle="round", zorder=5)
        return
    if visual == "dots":
        c.dot_cluster(x + pw / 2, y + ph * 0.42, n=10, seed=4, spread=0.03)
        return
    if visual == "fanout":
        _draw_fanout(c, x, y, pw, ph)
        return
    if visual == "chain":
        _draw_chain(c, x, y, pw, ph)
        return


def _draw_fanout(c: Canvas, x, y, pw, ph) -> None:
    """Generic parallel fan-out inside a comparison panel (train → boots → trees → average)."""
    cx = x + pw / 2
    train_w, train_h = min(0.22, pw * 0.55), 0.08
    train_y = y + ph - 0.30
    c.card(cx - train_w / 2, train_y, train_w, train_h, WHITE, STROKE_MED, lw=1.1, radius=0.03)
    c.dot_cluster(cx, train_y + train_h * 0.62, n=6, seed=21, spread=0.014, r0=0.007)
    c.label(cx, train_y + 0.018, "train", size=6.6)
    bw = min(0.11, (pw - 0.08) / 3)
    gap = (pw - 0.06 - 3 * bw) / 2
    boot_xs = [x + 0.03 + i * (bw + gap) for i in range(3)]
    boot_y, tree_y = y + 0.30, y + 0.18
    for i, bx in enumerate(boot_xs):
        c.card(bx, boot_y, bw, 0.09, WHITE, STROKE_HAIRLINE, lw=1.05, radius=0.025)
        c.dot_cluster(bx + bw / 2, boot_y + 0.055, n=3, seed=30 + i, spread=0.010, r0=0.006)
        c.label(bx + bw / 2, boot_y + 0.018, "boot", size=6.2)
        c.arrow(cx, train_y, bx + bw / 2, boot_y + 0.09, rad=(-0.18, 0.0, 0.18)[i], lw=1.1, scale=8)
        c.card(bx, tree_y, bw, 0.075, BG_LAVENDER, STROKE_HAIRLINE, lw=1.05, radius=0.024)
        c.label(bx + bw / 2, tree_y + 0.038, "tree", size=6.6)
        c.arrow(bx + bw / 2, boot_y, bx + bw / 2, tree_y + 0.075, rad=0.06 * (i - 1), lw=1.0, scale=7)
    c.card(cx - 0.12, y + 0.055, 0.24, 0.085, BG_MINT, STROKE_HAIRLINE, lw=1.15, radius=0.03)
    c.label(cx, y + 0.098, "average", size=8.5, family=FONT_HEADING)
    for i, bx in enumerate(boot_xs):
        c.arrow(bx + bw / 2, tree_y, cx, y + 0.14, ARROW_GRAY, rad=(0.16, 0.0, -0.16)[i], lw=1.1, scale=7)


def _draw_chain(c: Canvas, x, y, pw, ph) -> None:
    """Generic sequential residual chain inside a comparison panel."""
    cx = x + pw / 2
    train_w, train_h = min(0.21, pw * 0.50), 0.08
    train_y = y + ph - 0.30
    c.card(cx - train_w / 2, train_y, train_w, train_h, WHITE, STROKE_MED, lw=1.1, radius=0.03)
    c.dot_cluster(cx, train_y + train_h * 0.62, n=6, seed=44, spread=0.014, r0=0.007)
    c.label(cx, train_y + 0.018, "train", size=6.6)
    names = [("m1", BG_BLUE, STROKE_HAIRLINE), ("resid", BG_ROSE, STROKE_HAIRLINE), ("m2", BG_AMBER, STROKE_HAIRLINE)]
    bw = min(0.11, (pw - 0.08) / 3)
    gap = (pw - 0.06 - 3 * bw) / 2
    xs = [x + 0.03 + i * (bw + gap) for i in range(3)]
    bead_y = y + 0.26
    for i, (sx, (name, bg, ec)) in enumerate(zip(xs, names)):
        c.card(sx, bead_y, bw, 0.09, bg, ec, lw=1.05, radius=0.026)
        c.label(sx + bw / 2, bead_y + 0.045, name, size=7.4, family=FONT_HEADING)
        if i == 0:
            c.arrow(cx, train_y, sx + bw / 2, bead_y + 0.09, rad=0.14, lw=1.1, scale=8)
        else:
            c.arrow(xs[i - 1] + bw, bead_y + 0.045, sx, bead_y + 0.045, rad=0.12, lw=1.1, scale=8)
    c.card(cx - 0.12, y + 0.055, 0.24, 0.085, BG_MINT, STROKE_HAIRLINE, lw=1.15, radius=0.03)
    c.label(cx, y + 0.098, "weighted sum", size=8.0, family=FONT_HEADING)
    c.arrow(xs[-1] + bw / 2, bead_y, cx, y + 0.14, ARROW_GRAY, rad=0.14, lw=1.1, scale=7)


def partition_bars(
    splits: Sequence,
    title: str,
    style: Style | str = Style.A,
    *,
    labels: Sequence[str] | None = None,
    subtitle: str | None = None,
    legend: str | None = None,
    height: float = 5.45,
) -> Figure:
    """Holdout / CV / nested-style partition panels.

    Defaults to Style A (canonical whiteboard). Pass ``style=Style.B`` for a
    special-case gradient comparison slide. ``splits`` is a list of panels
    with ``title``, ``kicker``, ``api``, ``bars`` (list of
    ``[(frac, color), ...]`` rows), and ``body``. ``labels`` optionally
    overrides panel titles.
    """
    panels = []
    for i, raw in enumerate(splits):
        panel = _as_panel(raw)
        if labels and i < len(labels):
            panel.title = labels[i]
        if panel.visual == "none":
            panel.visual = "bars"
        panels.append(panel)
    return comparison(
        panels,
        title=title,
        style=style,
        subtitle=subtitle,
        footnote=legend,
        height=height,
    )


def width_comparison(
    title: str,
    style: Style | str = Style.A,
    *,
    left: Mapping | Panel | None = None,
    right: Mapping | Panel | None = None,
    subtitle: str | None = None,
    code: Mapping | None = None,
    height: float = 5.2,
) -> Figure:
    """Point estimate vs interval / coverage-band comparison.

    Defaults to Style A (canonical whiteboard). Pass ``style=Style.B`` for a
    special-case gradient hero with an optional dark code inset.
    """
    left_p = _as_panel(
        left
        or {
            "title": "predict()",
            "kicker": "one number",
            "body": "No width.\nNo coverage claim.",
            "visual": "point",
        }
    )
    right_p = _as_panel(
        right
        or {
            "title": "conformal_predict",
            "kicker": "interval",
            "body": "Score residuals.\nTake a quantile.",
            "visual": "band",
        }
    )
    if not left_p.visual or left_p.visual == "none":
        left_p.visual = "point"
    if not right_p.visual or right_p.visual == "none":
        right_p.visual = "band"
    style = Style.parse(style)
    c = Canvas(height=height, style=style)
    c.title(title, y=0.935, size=17.5, sub=subtitle)
    # Two glass cards sitting above an optional code inset.
    top = 0.28 if code else 0.12
    ph = 0.52 if code else 0.68
    for x, panel in ((0.04, left_p), (0.56, right_p)):
        if style is Style.B:
            c.glass(x, top, 0.40, ph, radius=0.04)
            ink = WHITE
            kick = GOLD
        else:
            c.card(x, top, 0.40, ph, WHITE, BORDER, radius=0.04)
            ink, kick = TEXT_HEADING, TEXT_MUTED
        c.label(x + 0.20, top + ph - 0.08, panel.title, size=12, family=FONT_HEADING, color=ink)
        if panel.kicker:
            c.label(x + 0.20, top + ph - 0.14, panel.kicker, size=8, weight="regular", color=kick)
        _draw_panel_visual(c, panel, x, top, 0.40, ph, style)
        if panel.body:
            c.label(x + 0.20, top + 0.06, panel.body, size=8, weight="regular", color=ink)
    c.arrow(0.45, top + ph / 2, 0.55, top + ph / 2, TEXT_ON_DARK if style is Style.B else ARROW_GRAY, rad=0.16, lw=1.4, scale=12)
    if code:
        filename = code.get("filename", "snippet.py")
        lines = code.get("lines") or str(code.get("code", "")).splitlines()
        c.code_window(0.16, 0.05, 0.68, 0.18, filename, list(lines)[:4])
    return c.fig


def interval_vs_point(title: str = "Point vs conformal", **kwargs) -> Figure:
    """Alias of :func:`width_comparison` (point vs interval)."""
    return width_comparison(title, **kwargs)


def annotated_code_window(
    code: str,
    filename: str = "snippet.py",
    annotations: Sequence[Mapping] | None = None,
    *,
    title: str | None = None,
    subtitle: str | None = None,
    style: Style | str = Style.A,
    language: str = "python",
    height: float = 5.55,
    also_svg: Path | None = None,
) -> Figure:
    """Traffic-light code pane with annotation pills.

    Defaults to Style A (canonical whiteboard). Pass ``style=Style.B`` for a
    special-case purple→pink code+visual hero panel.
    """
    style = Style.parse(style)
    lines = code.splitlines()
    c = Canvas(height=height, style=style)
    if title:
        c.title(title, y=0.935, size=17, sub=subtitle)
    y0 = c.code_window(0.05, 0.10, 0.62, 0.70, filename, lines)

    default_pills = (
        (DATA_BLUE, "#0d47a1"),
        ("#C8E6C9", "#1b5e20"),
        ("#FFE0B2", "#e65100"),
        (BG_LAVENDER, "#4a148c"),
    )
    highlights = {4: ACCENT_BLUE, 8: ACCENT_GREEN, 9: ACCENT_ORANGE}
    for idx, color in highlights.items():
        if idx < len(lines):
            yy = y0 - idx * 0.042
            c.ax.add_patch(Rectangle((0.055, yy - 0.016), 0.60, 0.032, facecolor=color, edgecolor="none", alpha=0.18, zorder=4))

    anns = list(annotations or [])
    n = max(len(anns), 1)
    for i, ann in enumerate(anns):
        line = int(ann.get("line", i + 1))
        text = ann.get("text", "")
        fc, ink = default_pills[i % len(default_pills)]
        if ann.get("color"):
            sw = resolve_section(ann["color"])
            fc, ink = sw["bg"], sw["text"]
        # 1-based line index in the window; clamp
        idx = max(line - 1, 0)
        line_y = y0 - idx * 0.042
        pill_y = 0.72 - (i + 0.5) * (0.55 / n) - 0.04
        c.pill(0.72, pill_y, 0.24, 0.085, text, fc=fc, ec=TEXT_ON_DARK if style is Style.B else BORDER, color=ink, size=7.6)
        c.arrow(
            0.665,
            line_y,
            0.715,
            pill_y + 0.042,
            color=TEXT_ON_DARK if style is Style.B else ARROW_GRAY,
            rad=0.18,
            lw=1.35,
            scale=11,
        )

    if also_svg is not None:
        try:
            from .diagram_generator import annotated_code as _svg_annotated

            doc = _svg_annotated(
                code,
                language=language,
                filename=filename,
                annotations=[{"line": a.get("line", 1), "text": a.get("text", ""), "side": a.get("side", "right")} for a in anns],
            )
            also_svg.parent.mkdir(parents=True, exist_ok=True)
            doc.save(str(also_svg))
        except Exception:
            pass
    return c.fig


def transformation(
    input_label=None,
    process_label=None,
    output_label=None,
    style: Style | str = Style.A,
    *,
    title: str = "",
    rows: Sequence[Sequence] | None = None,
    reuse: tuple[str, str] | None = None,
    reuse_label: str = "reuse",
    warning: str | None = None,
    footnote: str | None = None,
    height: float = 5.25,
) -> Figure:
    """Input → process → output. One row, or stacked rows that share a blueprint.

    Short form::

        transformation("train", "prep()", "blueprint", title="prep learns")

    Multi-row form (prep vs bake)::

        transformation(rows=[ [...], [...] ], reuse=("blueprint", "bake()"), ...)
    """
    style = Style.parse(style)
    if rows is None:
        if input_label is None or process_label is None or output_label is None:
            raise ValueError("transformation() needs input/process/output labels or rows=")
        rows = [[input_label, process_label, output_label]]
    parsed_rows = [[_as_node(n) for n in row] for row in rows]
    ncols = max(len(r) for r in parsed_rows)
    nrows = len(parsed_rows)

    c = Canvas(height=height, style=style)
    if title:
        c.title(title, y=0.94, size=18)

    # Column x positions and per-row y
    xs = [0.04, 0.34, 0.68] if ncols == 3 else list(np.linspace(0.06, 0.70, ncols))
    ws = [0.20, 0.22, 0.28] if ncols == 3 else [0.22] * ncols
    if nrows == 1:
        ys = [0.38]
    else:
        top = 0.58
        ys = [top - i * 0.40 for i in range(nrows)]
    h = 0.24
    centers: dict[str, tuple[float, float]] = {}

    arrow_c = TEXT_ON_DARK if style is Style.B else ARROW_GRAY
    good_c = ARROW_GRAY if style is Style.A else TEXT_ON_DARK

    for r_i, row in enumerate(parsed_rows):
        y = ys[r_i]
        for c_i, node in enumerate(row):
            x, w = xs[c_i], ws[min(c_i, len(ws) - 1)]
            if style is Style.B:
                c.glass(x, y, w, h, radius=0.04)
                c.label(x + w / 2, y + 0.16, node.label, size=13, family=FONT_HEADING, color=TEXT_ON_DARK)
                if node.sub:
                    c.label(x + w / 2, y + 0.075, node.sub, size=8.2, weight="regular", color=GOLD)
            else:
                c.well(
                    x,
                    y,
                    w,
                    h,
                    color=node.color,
                    title=node.label,
                    sub=node.sub,
                    kind=node.kind,
                    seed=2 + r_i * 3 + c_i,
                    icon=node.icon or None,
                )
            centers[node.label] = (x + w / 2, y + h / 2)
            if c_i:
                px, pw = xs[c_i - 1], ws[min(c_i - 1, len(ws) - 1)]
                color = good_c if c_i == len(row) - 1 else arrow_c
                rad = 0.10 if (r_i + c_i) % 2 == 0 else -0.10
                if c_i == len(row) - 1:
                    rad = -0.08 if r_i == 0 else 0.08
                c.arrow(px + pw, y + h / 2, x, y + h / 2, color, rad=rad)

    if reuse and reuse[0] in centers and reuse[1] in centers:
        x1, y1 = centers[reuse[0]]
        x2, y2 = centers[reuse[1]]
        c.arrow(x1, y1 - 0.12, x2, y2 + 0.12, arrow_c, rad=0.24, lw=1.2)
        c.label(
            (x1 + x2) / 2 + 0.055,
            (y1 + y2) / 2 + 0.01,
            wrap_label(reuse_label, 12),
            size=7.2,
            weight="regular",
            color=TEXT_MUTED,
            style="italic",
        )

    if warning:
        c.warning(warning)
    if footnote:
        c.label(0.50, 0.06, footnote, size=8, weight="regular", color=TEXT_MUTED, style="italic")
    return c.fig


# ---------------------------------------------------------------------------
# Specimen helpers (style-preview gallery — still public, still API)
# ---------------------------------------------------------------------------


def token_board() -> Figure:
    c = Canvas(height=6.2, style=Style.A, facecolor=WHITE)
    ax = c.ax
    ax.text(0.03, 0.955, "DDODS token board", fontsize=18, fontfamily=FONT_HEADING, fontweight="bold", color=TEXT_HEADING, va="top")
    ax.plot([0.03, 0.03 + 60 / 800], [0.905, 0.905], color=ACCENT_ORANGE, lw=3.1, solid_capstyle="round")
    ax.text(
        0.03,
        0.875,
        "Ayu dark (2026-12-03): tinted navy wells + slate hairlines. Body ink #E6EDF7 on navy #0F1626.",
        fontsize=8.6,
        fontfamily=FONT_BODY,
        color=TEXT_PRIMARY,
        va="top",
    )
    bgs = [
        ("--bg-section-mint", BG_MINT, ACCENT_GREEN),
        ("--bg-section-amber", BG_AMBER, ACCENT_ORANGE),
        ("--bg-section-blue", BG_BLUE, ACCENT_BLUE),
        ("--bg-section-lavender", BG_LAVENDER, ACCENT_PURPLE),
        ("--bg-section-rose", BG_ROSE, ACCENT_RED),
    ]
    extras = [
        ("--bg-primary", WHITE, BORDER),
        ("--bg-code", BG_CODE, "#2d2d44"),
        ("--bg-sidebar", BG_SIDEBAR, "#2d2d44"),
    ]
    accents = [
        ("--accent-green", ACCENT_GREEN),
        ("--accent-orange", ACCENT_ORANGE),
        ("--accent-blue", ACCENT_BLUE),
        ("--accent-red", ACCENT_RED),
        ("--accent-purple", ACCENT_PURPLE),
    ]

    def swatch_row(items, y, kind):
        n = len(items)
        gap = 0.016
        w = (0.94 - gap * (n - 1)) / n
        for i, item in enumerate(items):
            x = 0.03 + i * (w + gap)
            if kind == "bg":
                name, fill, edge = item
                c.card(x, y, w, 0.155, fill, edge, lw=1.8, radius=0.022)
                label_c = TEXT_ON_DARK if fill in (BG_CODE, BG_SIDEBAR) else TEXT_PRIMARY
                ax.text(x + w / 2, y + 0.098, name, ha="center", va="center", fontsize=6.2, fontfamily=FONT_CODE, color=label_c)
                ax.text(x + w / 2, y + 0.048, fill, ha="center", va="center", fontsize=8.2, fontfamily=FONT_CODE, color=label_c, fontweight="bold")
            else:
                name, fill = item
                c.card(x, y, w, 0.155, fill, fill, lw=0, radius=0.022)
                ink = BG_PAPER
                ax.text(x + w / 2, y + 0.098, name, ha="center", va="center", fontsize=6.2, fontfamily=FONT_CODE, color=ink)
                ax.text(x + w / 2, y + 0.048, fill, ha="center", va="center", fontsize=8.2, fontfamily=FONT_CODE, color=ink, fontweight="bold")

    ax.text(0.03, 0.825, "Section backgrounds", fontsize=10, fontfamily=FONT_HEADING, color=TEXT_HEADING, fontweight="bold")
    swatch_row(bgs, 0.64, "bg")
    ax.text(0.03, 0.595, "Surfaces", fontsize=10, fontfamily=FONT_HEADING, color=TEXT_HEADING, fontweight="bold")
    swatch_row(extras, 0.41, "bg")
    ax.text(0.03, 0.365, "Accents  ·  green is a border/icon, not solo essential text", fontsize=10, fontfamily=FONT_HEADING, color=TEXT_HEADING, fontweight="bold")
    swatch_row(accents, 0.18, "accent")
    ax.text(
        0.03,
        0.08,
        "Text  #E6EDF7 body/title   #98A5C3 caption   paper #0F1626   strokes #34456B / #4A5E88",
        fontsize=8,
        fontfamily=FONT_CODE,
        color=TEXT_PRIMARY,
    )
    return c.fig


def typography_specimen() -> Figure:
    import textwrap

    c = Canvas(height=5.4, style=Style.A, facecolor=WHITE)
    ax = c.ax
    ax.text(0.045, 0.90, "Heading one — Georgia / Playfair", fontsize=22, fontfamily=FONT_HEADING, fontweight="bold", color=TEXT_HEADING)
    ax.text(0.045, 0.76, "Heading two — the orange rule", fontsize=16, fontfamily=FONT_HEADING, fontweight="bold", color=TEXT_HEADING)
    ax.plot([0.045, 0.045 + 60 / 800], [0.725, 0.725], color=ACCENT_ORANGE, lw=3.2, solid_capstyle="round")
    ax.text(0.045, 0.66, "Heading three — still serif, no decoration", fontsize=12, fontfamily=FONT_HEADING, fontweight="bold", color=TEXT_PRIMARY)
    body = "\n".join(
        textwrap.wrap(
            "Body is Inter (or Segoe UI / system-ui). Tight letter-spacing on "
            "headings, generous whitespace, restrained weight. A visual every "
            "two or three paragraphs — diagram, then prose, then code, then plot.",
            width=78,
        )
    )
    ax.text(0.045, 0.56, body, fontsize=10.5, fontfamily=FONT_BODY, color=TEXT_PRIMARY, va="top", linespacing=1.45)
    ax.text(
        0.045,
        0.30,
        "Caption — same stack, italic, 0.85em. Use for figure lessons, not body.",
        fontsize=9,
        fontfamily=FONT_BODY,
        style="italic",
        color=TEXT_MUTED,
    )
    c.card(0.045, 0.06, 0.91, 0.18, BG_CODE, "#2d2d44", lw=0.8, radius=0.022)
    ax.text(0.075, 0.155, "wf = workflow().add_recipe(rec).add_model(linear_reg())", fontsize=9.5, fontfamily=FONT_CODE, color="#cdd6f4", va="center")
    ax.text(0.075, 0.10, "JetBrains Mono  ·  code background #1e1e2e", fontsize=8, fontfamily=FONT_CODE, color="#a0a0b0", va="center")
    return c.fig


def callout_stack(
    cards: Sequence[tuple[str, str, str, str]] | None = None,
    *,
    title: str | None = None,
) -> Figure:
    """Five semantic pastel cards. No in-figure title — the page H2 names the stack."""
    default = [
        ("Insight", BG_LAVENDER, ACCENT_PURPLE, "Recipe.prep learns on the training window only. bake() applies those statistics — it does not refit them."),
        ("Warning", BG_AMBER, ACCENT_ORANGE, "time_series_cv uses initial=, assess=, slice_limit= — not v=. A random v-fold will leak the future."),
        ("Key Point", BG_MINT, ACCENT_GREEN, "A Workflow is add_recipe() (or add_formula()) plus add_model(). Fit the bundle, not the spec alone."),
        ("Danger", BG_ROSE, ACCENT_RED, "Never score or tune on the holdout. Nested CV keeps the outer test set untouched until the end."),
        ("Info", BG_BLUE, ACCENT_BLUE, "Accent green fails AA as solo text (3.07:1). Pair it with a hairline, an icon, and #2C3E50 body copy."),
    ]
    cards = list(cards or default)
    # Tall canvas so 10–12px gutters fit without eating an outer heading.
    c = Canvas(height=7.35, style=Style.A, facecolor=WHITE)
    if title:
        # Optional author title — must not equal a preview-page H2.
        c.title(title, y=0.955, size=16)
        top = 0.82
    else:
        top = 0.955
    n = len(cards)
    gap = max(0.028, MIN_GUTTER_PX / (c.layout.fig_h_in * DPI) + 0.012)
    bottom = 0.045
    usable = top - bottom - gap * (n - 1)
    h = min(0.155, usable / n)
    for i, (card_title, bg, accent, body) in enumerate(cards):
        y = top - (i + 1) * h - i * gap
        c.callout_card(0.04, y, 0.92, h, card_title, body, bg, accent)
    c.layout.reserve_caption_band(CAPTION_BAND_TOP)
    c.label(
        0.50,
        0.022,
        "pastel wells  ·  cool-gray hairlines  ·  #2C3E50 body  ·  one kind per card",
        size=7.2,
        weight="regular",
        color=TEXT_MUTED,
        style="italic",
        kind="caption",
        reflow=False,
    )
    return c.fig


def tune_plot() -> Figure:
    apply_plot_theme()
    rng = np.random.default_rng(42)
    depths = np.arange(1, 9)
    rmse_tree = 2.8 / np.sqrt(depths) + 0.14 * rng.normal(size=len(depths))
    rmse_rf = 2.1 / np.sqrt(depths + 1) + 0.08 * rng.normal(size=len(depths))
    rmse_tree[-1] += 0.38
    rmse_tree[-2] += 0.16

    fig, ax = plt.subplots(figsize=(FIG_W, 4.5), dpi=DPI)
    fig.patch.set_facecolor(WHITE)
    ax.set_facecolor(WHITE)
    ax.fill_between(depths, rmse_tree, alpha=0.10, color=COURSE_COLORS[0])
    ax.fill_between(depths, rmse_rf, alpha=0.10, color=COURSE_COLORS[1])
    ax.plot(depths, rmse_tree, marker="o", markersize=7, markerfacecolor=WHITE, markeredgewidth=1.8, linewidth=2.3, label="decision_tree")
    ax.plot(depths, rmse_rf, marker="s", markersize=6.4, markerfacecolor=WHITE, markeredgewidth=1.8, linewidth=2.3, label="rand_forest")
    ax.axvline(5, color=ACCENT_ORANGE, ls="--", lw=1.15, alpha=0.9)
    ymax = max(rmse_tree.max(), rmse_rf.max())
    ax.text(5.12, ymax * 0.93, "select_best()", fontsize=8.4, fontfamily=FONT_BODY, color=ACCENT_ORANGE)
    ax.set_xlabel("tree_depth", fontfamily=FONT_BODY)
    ax.set_ylabel("RMSE  (resample mean)", fontfamily=FONT_BODY)
    ax.set_title("Tune results on synthetic folds", fontfamily=FONT_HEADING, color=TEXT_HEADING, loc="left")
    ax.legend(frameon=False, prop={"family": FONT_BODY})
    ax.set_xticks(depths)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(FONT_BODY)
    fig.text(
        0.04,
        0.02,
        "apply_plot_theme()  ·  COURSE_COLORS cycle  ·  synthetic data, not a fitted engine",
        fontsize=8,
        fontfamily=FONT_BODY,
        color=TEXT_MUTED,
        style="italic",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


def page_density_mock() -> Figure:
    import textwrap

    c = Canvas(height=6.35, style=Style.A, facecolor="#F3F1EC")
    ax = c.ax
    ax.text(0.50, 0.965, "Same fragment, two densities", fontsize=16, fontfamily=FONT_HEADING, fontweight="bold", color=TEXT_HEADING, ha="center", va="top")

    c.card(0.025, 0.05, 0.45, 0.86, WHITE, BORDER, lw=1.0, radius=0.018)
    ax.text(0.25, 0.87, "BEFORE  ·  plain markdown", fontsize=8, fontfamily=FONT_BODY, fontweight="bold", color=TEXT_MUTED, ha="center")
    ax.text(0.05, 0.80, "A model workflow", fontsize=11, fontfamily="DejaVu Sans", color="#333333")
    plain = "\n".join(
        textwrap.wrap(
            "A workflow binds a preprocessor to a model specification. You add a "
            "recipe or a formula, then add a model, then fit. The recipe must be "
            "prepped on training data. Baking applies the stored statistics to new "
            "rows. If you prep on the test set you leak the future into the features. "
            "Cross-validation repeats the same contract on each fold.",
            width=38,
        )
    )
    ax.text(0.05, 0.745, plain, fontsize=7.0, fontfamily="DejaVu Sans", color="#444444", va="top", linespacing=1.35)
    c.card(0.05, 0.18, 0.40, 0.16, "#F5F5F5", BORDER, lw=0.7, radius=0.012, shadow=False)
    ax.text(0.07, 0.30, "wf = workflow()", fontsize=7, fontfamily="DejaVu Sans Mono", color="#333333")
    ax.text(0.07, 0.25, "wf.add_recipe(rec)", fontsize=7, fontfamily="DejaVu Sans Mono", color="#333333")
    ax.text(0.07, 0.20, "wf.add_model(spec)", fontsize=7, fontfamily="DejaVu Sans Mono", color="#333333")
    ax.text(0.05, 0.11, "No diagram. No callout. No plot.", fontsize=7, fontfamily="DejaVu Sans", style="italic", color=TEXT_MUTED)

    c.card(0.525, 0.05, 0.45, 0.86, WHITE, STROKE_MED, lw=1.15, radius=0.018)
    ax.text(0.75, 0.87, "AFTER  ·  DDODS density", fontsize=8, fontfamily=FONT_BODY, fontweight="bold", color=ACCENT_BLUE, ha="center")
    ax.text(0.55, 0.805, "A model workflow", fontsize=11.5, fontfamily=FONT_HEADING, fontweight="bold", color=TEXT_HEADING)
    ax.plot([0.55, 0.55 + 60 / 800], [0.782, 0.782], color=ACCENT_ORANGE, lw=2.5, solid_capstyle="round")

    c.card(0.55, 0.655, 0.11, 0.09, WHITE, STROKE_HAIRLINE, lw=1.05, radius=0.02, shadow=True)
    c.dot_cluster(0.605, 0.715, n=5, seed=9, spread=0.014, r0=0.008)
    ax.text(0.605, 0.672, "recipe", fontsize=6.2, fontfamily=FONT_BODY, color=TEXT_HEADING, ha="center")
    c.card(0.68, 0.655, 0.11, 0.09, BG_LAVENDER, STROKE_HAIRLINE, lw=1.05, radius=0.02)
    ax.text(0.735, 0.700, "+ spec", fontsize=6.4, fontfamily=FONT_BODY, color=TEXT_HEADING, ha="center")
    c.card(0.81, 0.655, 0.12, 0.09, BG_AMBER, STROKE_HAIRLINE, lw=1.05, radius=0.02)
    ax.text(0.87, 0.700, "fit()", fontsize=6.4, fontfamily=FONT_BODY, color=TEXT_HEADING, ha="center")
    c.arrow(0.662, 0.70, 0.678, 0.70, rad=0.0, lw=1.0, scale=8)
    c.arrow(0.792, 0.70, 0.808, 0.70, rad=0.0, lw=1.0, scale=8)

    ax.text(
        0.55,
        0.630,
        "Bind the preprocessor to the spec,\nthen fit the bundle — not the estimator alone.",
        fontsize=6.7,
        fontfamily=FONT_BODY,
        color=TEXT_PRIMARY,
        va="top",
        linespacing=1.35,
    )
    c.card(0.55, 0.43, 0.39, 0.11, BG_LAVENDER, ACCENT_PURPLE, lw=0, radius=0.016)
    ax.add_patch(Rectangle((0.55, 0.438), 0.008, 0.094, facecolor=ACCENT_PURPLE, edgecolor="none", zorder=4))
    ax.text(0.575, 0.485, "Insight  ·  prep on train, bake on new_data.", fontsize=6.3, fontfamily=FONT_BODY, color=TEXT_PRIMARY, va="center")
    c.code_window(0.55, 0.22, 0.39, 0.19, "workflow_fit.py", ["wf.add_recipe(rec).add_model(spec)", "fit = wf.fit(train)"], z=3)

    xs = np.linspace(0.57, 0.91, 12)
    ys = 0.135 + 0.045 * np.array([0.85, 0.72, 0.58, 0.50, 0.42, 0.40, 0.38, 0.46, 0.36, 0.34, 0.32, 0.31])
    ax.plot(xs, ys, color=COURSE_COLORS[0], lw=1.5, zorder=5)
    ax.plot(xs, ys - 0.022, color=COURSE_COLORS[1], lw=1.25, zorder=5)
    ax.fill_between(xs, ys - 0.022, ys, color=COURSE_COLORS[0], alpha=0.08, zorder=4)
    ax.text(0.55, 0.08, "diagram → sentence → callout → code → plot", fontsize=6.3, fontfamily=FONT_BODY, style="italic", color=TEXT_MUTED)
    return c.fig


# ---------------------------------------------------------------------------
# Preview registry — single source of truth for the 12 stems
# ---------------------------------------------------------------------------

WORKFLOW_SNIPPET = """from py_recipes import recipe
from py_parsnip import linear_reg
from py_workflows import workflow

rec = recipe("sales ~ price", train)
rec.step_normalize()
rec.step_lag(lags=[1, 7])

wf = workflow().add_recipe(rec).add_model(linear_reg())
fit = wf.fit(train)"""


def _fig_annotated_code() -> Figure:
    return annotated_code_window(
        WORKFLOW_SNIPPET,
        filename="workflow_fit.py",
        annotations=[
            {"line": 5, "text": "recipe on train", "color": "blue"},
            {"line": 9, "text": "bind before fit", "color": "mint"},
            {"line": 10, "text": "then fit()", "color": "amber"},
        ],
        title="recipe  →  workflow  →  fit",
        subtitle="Bind the bundle. Fit once.  ·  Style B",
        style=Style.B,
    )


def _fig_prep_bake() -> Figure:
    return transformation(
        title="prep learns  ·  bake applies",
        style=Style.A,
        rows=[
            [
                {"label": "train", "kind": "data", "color": "blue"},
                {"label": "prep()", "sub": "learn stats", "color": "mint", "icon": "magnifier"},
                {"label": "blueprint", "sub": "leak-safe", "color": "mint", "icon": "checkmark"},
            ],
            [
                {"label": "new_data", "kind": "data", "color": "blue"},
                {"label": "bake()", "sub": "apply only", "color": "amber", "icon": "gear"},
                {"label": "baked", "sub": "same stats", "color": "mint"},
            ],
        ],
        reuse=("blueprint", "bake()"),
        reuse_label="reuse",
        warning="never prep(test)  —  that path leaks the future",
    )


def _fig_holdout_cv() -> Figure:
    return partition_bars(
        [
            {
                "title": "Holdout",
                "kicker": "1 look",
                "api": "initial_time_split",
                "bars": [[(0.78, "data"), (0.22, "coral")]],
                "body": "Train once.\nTest once.",
            },
            {
                "title": "CV",
                "kicker": "k windows",
                "api": "time_series_cv",
                "bars": [
                    [(0.55, "data"), (0.20, "gold"), (0.25, "rest")],
                    [(0.70, "data"), (0.20, "gold"), (0.10, "rest")],
                    [(0.85, "data"), (0.15, "gold")],
                ],
                "body": "Many trains.\nAssess slides.",
            },
            {
                "title": "Nested CV",
                "kicker": "outer sealed",
                "api": "time_series_nested_cv",
                "bars": [
                    [(0.78, "data"), (0.22, "coral")],
                    [(0.40, "data"), (0.18, "gold"), (0.20, "data"), (0.22, "rest")],
                    [(0.55, "data"), (0.18, "gold"), (0.05, "data"), (0.22, "rest")],
                ],
                "body": "Tune inside.\nTest stays shut.",
            },
        ],
        title="Holdout  vs  CV  vs  Nested CV",
        subtitle="How many times the test set stays sealed",
        legend="Blue = train   ·   gold = assess   ·   coral = sealed / do-not-touch",
        style=Style.B,
    )


def _fig_workflow_bundle() -> Figure:
    return flow_diagram(
        steps=[
            {"label": "workflow", "sub": "add_recipe + add_model", "color": "mint"},
            {"label": "fit()", "sub": "bundle", "color": "amber"},
        ],
        sources=[
            {"label": "recipe", "sub": "prep later", "kind": "data", "color": "blue"},
            {"label": "model_spec", "sub": "unfitted", "kind": "hex", "color": "lavender"},
        ],
        title="Workflow  =  recipe  +  spec",
        footnote="Ingredients combine — never fit the estimator alone",
        style=Style.A,
        height=4.55,
    )


def _fig_bagging_boosting() -> Figure:
    """Style A parallel-vs-sequential specimen (REFERENCE_COMPOSITION §1)."""
    c = Canvas(height=5.75, style=Style.A)
    c.title("Parallel vs sequential", y=0.945, size=17)
    c.label(0.50, 0.868, "ensembles fan out   ·   residuals chain", size=8.2, weight="regular", color=TEXT_MUTED, kind="title", reflow=False)
    c.ax.add_patch(
        FancyBboxPatch((0.02, 0.05), 0.46, 0.74, boxstyle="round,pad=0.004,rounding_size=0.04", linewidth=0, facecolor=BG_BLUE, alpha=0.28, zorder=1, mutation_aspect=1.0)
    )
    c.ax.add_patch(
        FancyBboxPatch((0.52, 0.05), 0.46, 0.74, boxstyle="round,pad=0.004,rounding_size=0.04", linewidth=0, facecolor=BG_AMBER, alpha=0.32, zorder=1, mutation_aspect=1.0)
    )
    c.label(0.255, 0.80, "Bagging  ·  parallel", size=12, family=FONT_HEADING)
    c.label(0.745, 0.80, "Boosting  ·  sequential", size=12, family=FONT_HEADING)

    c.card(0.145, 0.655, 0.22, 0.10, WHITE, STROKE_MED, lw=1.15, radius=0.036)
    c.dot_cluster(0.255, 0.72, n=8, seed=21, spread=0.016, r0=0.009)
    c.label(0.255, 0.668, "train", size=7.4)
    boot_xs = (0.06, 0.185, 0.31)
    for i, bx in enumerate(boot_xs):
        c.card(bx, 0.46, 0.11, 0.11, WHITE, STROKE_HAIRLINE, lw=1.1, radius=0.03)
        c.dot_cluster(bx + 0.055, 0.528, n=4, seed=30 + i, spread=0.012, r0=0.008)
        c.label(bx + 0.055, 0.478, "boot", size=6.6)
        c.arrow(0.255, 0.655, bx + 0.055, 0.575, rad=(-0.22, 0.04, 0.22)[i], lw=1.15, scale=9)
        c.card(bx, 0.30, 0.11, 0.09, BG_LAVENDER, STROKE_HAIRLINE, lw=1.1, radius=0.028)
        c.label(bx + 0.055, 0.345, "tree", size=7.4)
        c.arrow(bx + 0.055, 0.46, bx + 0.055, 0.395, rad=0.08 * (i - 1), lw=1.05, scale=8)
    c.card(0.13, 0.12, 0.25, 0.11, BG_MINT, STROKE_HAIRLINE, lw=1.15, radius=0.036)
    draw_icon(c.ax, "checkmark", 0.165, 0.175, 0.028, ICON_STROKE, z=6, lw=1.1)
    c.label(0.268, 0.175, "average", size=10, family=FONT_HEADING)
    for i, bx in enumerate(boot_xs):
        c.arrow(bx + 0.055, 0.30, 0.255, 0.235, ARROW_GRAY, rad=(0.18, 0.0, -0.18)[i], lw=1.15, scale=8)
    c.label(0.255, 0.085, "rand_forest  ·  bag_tree", size=6.6, weight="regular", family=FONT_CODE, color=TEXT_MUTED)

    c.card(0.64, 0.655, 0.21, 0.10, WHITE, STROKE_MED, lw=1.15, radius=0.036)
    c.dot_cluster(0.745, 0.72, n=8, seed=44, spread=0.016, r0=0.009)
    c.label(0.745, 0.668, "train", size=7.4)
    beads = [
        (0.56, "m1", BG_BLUE, STROKE_HAIRLINE),
        (0.68, "resid", BG_ROSE, STROKE_HAIRLINE),
        (0.80, "m2", BG_AMBER, STROKE_HAIRLINE),
    ]
    for i, (sx, name, bg, ec) in enumerate(beads):
        c.card(sx, 0.46, 0.11, 0.11, bg, ec, lw=1.1, radius=0.03)
        c.label(sx + 0.055, 0.515, name, size=8.0, family=FONT_HEADING)
        if i == 0:
            c.arrow(0.745, 0.655, sx + 0.055, 0.575, rad=0.16, lw=1.15, scale=9)
        else:
            prev = beads[i - 1][0]
            c.arrow(prev + 0.115, 0.515, sx, 0.515, rad=0.14, lw=1.15, scale=9)
    c.card(0.68, 0.30, 0.11, 0.09, BG_ROSE, STROKE_HAIRLINE, lw=1.1, radius=0.028)
    c.label(0.735, 0.345, "resid", size=7.2)
    c.card(0.82, 0.30, 0.11, 0.09, BG_LAVENDER, STROKE_HAIRLINE, lw=1.1, radius=0.028)
    c.label(0.875, 0.345, "m3", size=8.0, family=FONT_HEADING)
    c.arrow(0.855, 0.46, 0.735, 0.395, rad=0.22, lw=1.1, scale=8)
    c.arrow(0.795, 0.345, 0.82, 0.345, rad=0.10, lw=1.1, scale=8)
    c.card(0.62, 0.12, 0.25, 0.11, BG_MINT, STROKE_HAIRLINE, lw=1.15, radius=0.036)
    draw_icon(c.ax, "target", 0.655, 0.175, 0.028, ICON_STROKE, z=6, lw=1.1)
    c.label(0.76, 0.175, "weighted sum", size=9.0, family=FONT_HEADING)
    c.arrow(0.875, 0.30, 0.80, 0.235, ARROW_GRAY, rad=0.16, lw=1.15, scale=8)
    c.label(0.745, 0.085, "boost_tree  ·  fit_residuals", size=6.6, weight="regular", family=FONT_CODE, color=TEXT_MUTED)
    return c.fig


def _fig_point_conformal() -> Figure:
    return width_comparison(
        title="Point vs conformal",
        subtitle="One number  ·  or a coverage band",
        style=Style.B,
        code={
            "filename": "conformal.py",
            "lines": [
                "fit.conformal_predict(data, alpha=0.05)",
                "# distribution-free band, not a CI",
            ],
        },
    )


def _fig_operator_approve() -> Figure:
    return flow_diagram(
        steps=[
            {"label": "Proposal", "sub": "draft", "color": "amber", "icon": "gear"},
            {"label": "approve()", "sub": "human gate", "color": "lavender", "icon": "checkmark"},
            {"label": "execute", "sub": "mark_executed", "color": "mint", "icon": "target"},
        ],
        reject={"label": "reject()", "sub": "dead end", "color": "rose", "icon": "warning"},
        title="Approve before execute",
        footnote="human approve gate  ·  proposal must be approved before it runs",
        style=Style.A,
        height=4.55,
    )


PREVIEW_STEMS: dict[str, callable] = {
    "01-token-board": token_board,
    "02-typography-specimen": typography_specimen,
    "03-callout-stack": callout_stack,
    "04-annotated-code-window": _fig_annotated_code,
    "05-style-a-prep-vs-bake": _fig_prep_bake,
    "06-style-b-holdout-cv-nested": _fig_holdout_cv,
    "07-example-tune-plot": tune_plot,
    "08-before-after-page-mock": page_density_mock,
    "09-workflow-recipe-model": _fig_workflow_bundle,
    "10-style-a-bagging-vs-boosting": _fig_bagging_boosting,
    "11-style-b-point-vs-conformal": _fig_point_conformal,
    "12-style-a-operator-approve": _fig_operator_approve,
}


def build_preview_figure(stem: str) -> Figure:
    """Build one style-preview stem through the public API."""
    if stem not in PREVIEW_STEMS:
        raise KeyError(f"Unknown preview stem {stem!r}. Choose from {sorted(PREVIEW_STEMS)}")
    return PREVIEW_STEMS[stem]()


def write_annotated_code_svg(out_dir) -> Path | None:
    """Optional stdlib SVG twin for the annotated-code specimen."""
    try:
        from .diagram_generator import annotated_code as _svg_annotated
    except Exception:
        return None
    dest = Path(out_dir) / "04-annotated-code-window-diagram.svg"
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        doc = _svg_annotated(
            WORKFLOW_SNIPPET,
            language="python",
            filename="workflow_fit.py",
            annotations=[{"line": 9, "text": "Bind recipe + spec before fit", "side": "right"}],
        )
        doc.save(str(dest))
    except Exception:
        return None
    return dest
