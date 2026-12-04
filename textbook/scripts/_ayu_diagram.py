"""Small drawing kit for redrawing the book's concept diagrams in ayu dark.

Coordinates are in a "canvas" whose x runs 0..1024 left to right and whose y
runs 0..height top to bottom, the same space as a 1024-px-wide view of the
original figure. That lets each redraw follow the original layout box for box.
Written 2026-12-03 for the ayu-dark book refresh.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from textbook.ddods_styling_guide.graphics import ayu_dark as ay  # noqa: E402

ay.apply()
IMAGES = REPO / "textbook" / "textbook" / "images"
BG, PANEL, PANEL_HI, BORDER, TEXT, MUTED = ay.AYU_BG, ay.AYU_PANEL, ay.AYU_PANEL_HI, ay.AYU_BORDER, ay.AYU_TEXT, ay.AYU_MUTED
INK = "#0F1626"  # text on a solid accent fill
# accent per original hue
GREEN, ORANGE, PURPLE, BLUE, RED, CYAN, GREY = ("#9AD05A", "#FFB454", "#B58CF0", "#59A8F0",
                                                "#F07178", "#5CCFC6", "#98A5C3")
MONO = "DejaVu Sans Mono"


def mix(color, amount=0.22, base=BG):
    """Blend ``amount`` of an accent into the navy background (a dark tint)."""
    c, b = to_rgb(color), to_rgb(base)
    return tuple(b[i] + (c[i] - b[i]) * amount for i in range(3))


class Canvas:
    def __init__(self, height, width_px=1785, title=None, title_y=18, title_size=15):
        self.h = height
        w_in = width_px / 150
        self.fig = plt.figure(figsize=(w_in, w_in * height / 1024), facecolor=BG)
        self.ax = self.fig.add_axes([0, 0, 1, 1])
        self.ax.set_xlim(0, 1024)
        self.ax.set_ylim(height, 0)
        self.ax.axis("off")
        self.ax.set_facecolor(BG)
        self.s = 1.12 * w_in / (1785 / 150)  # font scale relative to the usual 1785-px figure
        if title:
            self.text(512, title_y, title, size=title_size, weight="bold")

    # ---- primitives -----------------------------------------------------
    def text(self, x, y, s, size=10, color=TEXT, ha="center", va="center", weight="normal", mono=False,
             style="normal", rotation=0):
        return self.ax.text(x, y, s, fontsize=size * self.s, color=color, ha=ha, va=va, weight=weight,
                            family=MONO if mono else None, style=style, rotation=rotation, zorder=5)

    def box(self, x0, y0, x1, y1, fill=None, edge=None, lw=1.2, r=6, solid=None, alpha=1.0, z=2):
        """``solid`` gives an accent-filled box; otherwise a tinted panel with an accent edge."""
        if solid is not None:
            fill, edge = solid, solid
        elif fill is None:
            fill = PANEL
        p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={r}",
                           fc=fill, ec=edge or BORDER, lw=lw, alpha=alpha, zorder=z, mutation_aspect=1)
        self.ax.add_patch(p)
        return p

    def card(self, x0, y0, x1, y1, accent, label=None, size=10, mono=False, solid=True, label_color=None):
        if solid:
            self.box(x0, y0, x1, y1, solid=accent)
            col = label_color or INK
        else:
            self.box(x0, y0, x1, y1, fill=mix(accent), edge=accent, lw=1.6)
            col = label_color or TEXT
        if label:
            self.text((x0 + x1) / 2, (y0 + y1) / 2, label, size=size, color=col, mono=mono,
                      weight="bold" if mono else "normal")

    def arrow(self, x0, y0, x1, y1, color=MUTED, lw=1.6, rad=0.0, head=10, style="-|>", ls="-", z=3):
        a = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=f"{style},head_length={head * 0.06},head_width={head * 0.035}",
                            connectionstyle=f"arc3,rad={rad}", color=color, lw=lw, linestyle=ls, zorder=z,
                            mutation_scale=10, shrinkA=0, shrinkB=0)
        self.ax.add_patch(a)
        return a

    def line(self, xs, ys, color=MUTED, lw=1.4, ls="-", z=3):
        self.ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z)

    def table(self, x0, y0, col_w, row_h, header, rows, accent, size=8.5, mono=False, header_h=None,
              aligns=None):
        """Header row filled with the accent; body rows on alternating dark panels."""
        header_h = header_h or row_h
        if isinstance(col_w, (int, float)):
            col_w = [col_w] * len(header)
        xs = [x0]
        for w in col_w:
            xs.append(xs[-1] + w)
        self.box(x0, y0, xs[-1], y0 + header_h, solid=accent, r=0)
        for j, h in enumerate(header):
            self.text((xs[j] + xs[j + 1]) / 2, y0 + header_h / 2, h, size=size, color=INK, weight="bold")
        y = y0 + header_h
        for i, row in enumerate(rows):
            self.box(x0, y, xs[-1], y + row_h, fill=PANEL if i % 2 == 0 else PANEL_HI, edge=BORDER, lw=0.6, r=0)
            for j, v in enumerate(row):
                al = (aligns or ["center"] * len(row))[j]
                xx = (xs[j] + xs[j + 1]) / 2 if al == "center" else (xs[j] + 6 if al == "left" else xs[j + 1] - 6)
                self.text(xx, y + row_h / 2, str(v), size=size, mono=mono, ha=al)
            y += row_h
        for xv in xs[1:-1]:
            self.line([xv, xv], [y0 + header_h, y], color=BORDER, lw=0.6)
        return xs, y

    def save(self, name, out=None):
        out = Path(out) if out else IMAGES
        path = out / name
        # Drawn natively dark, so skip the retheme hook (it would lighten INK labels).
        saver = ay._orig_savefig or type(self.fig).savefig
        saver(self.fig, path, dpi=150, facecolor=BG)
        plt.close(self.fig)
        return path
