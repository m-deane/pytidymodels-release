"""Draw pack SVG icons onto a matplotlib axes (Style A semantic slots).

Reads the lucide-style 24×24 stroke SVGs already in ``graphics/icons/``.
No third-party artwork is copied — these are the original course pack icons.
A geometric ``info`` glyph is drawn when the pack has no matching file.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Polygon
from matplotlib.path import Path as MplPath

ICON_DIR = Path(__file__).resolve().parent / "icons"

# Semantic callout kinds → pack file stem (or the geometric "info" glyph).
SEMANTIC_ICONS = {
    "insight": "magnifier",
    "warning": "warning",
    "key": "checkmark",
    "key point": "checkmark",
    "danger": "warning",
    "info": "info",
    "success": "checkmark",
    "data": "database",
    "search": "magnifier",
    "model": "gear",
    "target": "target",
    "fit": "target",
}

def resolve_icon_name(name: str) -> str:
    key = str(name).strip().casefold()
    return SEMANTIC_ICONS.get(key, key.replace(" ", "_"))


def icon_path(name: str) -> Path | None:
    stem = resolve_icon_name(name)
    if stem == "info":
        return None
    candidate = ICON_DIR / f"{stem}.svg"
    return candidate if candidate.is_file() else None


def draw_icon(ax, name, cx, cy, size, color, *, z=8, lw=1.1):
    """Draw a pack icon centred on ``(cx, cy)`` with width/height *size* (axes).

    Style A callers pass the cool-gray ``ICON_STROKE`` (``#B0B8C0``) so
    icon strokes stay hairline-light — never pure black.
    """
    stem = resolve_icon_name(name)
    if stem == "info" or icon_path(stem) is None:
        _draw_info_glyph(ax, cx, cy, size, color, z=z, lw=lw)
        return
    _draw_svg_icon(ax, icon_path(stem), cx, cy, size, color, z=z, lw=lw)


def _map_pt(svg_x: float, svg_y: float, cx: float, cy: float, size: float, vb: float = 24.0):
    """SVG (y-down, 24×24) → axes (y-up) around ``(cx, cy)``."""
    scale = size / vb
    return cx + (svg_x - vb / 2) * scale, cy - (svg_y - vb / 2) * scale


def _draw_info_glyph(ax, cx, cy, size, color, *, z=8, lw=1.1) -> None:
    r = size * 0.48
    ax.add_patch(
        Circle((cx, cy), r, facecolor="none", edgecolor=color, lw=lw, zorder=z)
    )
    ax.add_patch(
        Circle((cx, cy + r * 0.38), r * 0.11, facecolor=color, edgecolor="none", zorder=z)
    )
    ax.plot(
        [cx, cx],
        [cy - r * 0.42, cy + r * 0.12],
        color=color,
        lw=lw * 1.15,
        solid_capstyle="round",
        zorder=z,
    )


def _draw_svg_icon(ax, path: Path, cx, cy, size, color, *, z=8, lw=1.35) -> None:
    try:
        root = ET.parse(path).getroot()
    except ET.ParseError:
        _draw_info_glyph(ax, cx, cy, size, color, z=z, lw=lw)
        return
    vb = _viewbox_size(root)
    for el in list(root):
        tag = el.tag.split("}")[-1]
        if tag == "circle":
            sx = float(el.get("cx", 0))
            sy = float(el.get("cy", 0))
            sr = float(el.get("r", 1))
            px, py = _map_pt(sx, sy, cx, cy, size, vb)
            fill = el.get("fill")
            facecolor = color if fill and fill != "none" else "none"
            ax.add_patch(
                Circle(
                    (px, py),
                    sr * (size / vb),
                    facecolor=facecolor,
                    edgecolor=color,
                    lw=lw,
                    zorder=z,
                )
            )
        elif tag == "line":
            x1, y1 = _map_pt(float(el.get("x1", 0)), float(el.get("y1", 0)), cx, cy, size, vb)
            x2, y2 = _map_pt(float(el.get("x2", 0)), float(el.get("y2", 0)), cx, cy, size, vb)
            ax.plot([x1, x2], [y1, y2], color=color, lw=lw, solid_capstyle="round", zorder=z)
        elif tag == "polyline":
            pts = _parse_points(el.get("points", ""))
            if len(pts) >= 2:
                mapped = [_map_pt(x, y, cx, cy, size, vb) for x, y in pts]
                xs, ys = zip(*mapped)
                ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", solid_joinstyle="round", zorder=z)
        elif tag == "polygon":
            pts = _parse_points(el.get("points", ""))
            if len(pts) >= 3:
                mapped = [_map_pt(x, y, cx, cy, size, vb) for x, y in pts]
                ax.add_patch(Polygon(mapped, closed=True, facecolor="none", edgecolor=color, lw=lw, zorder=z))
        elif tag == "path":
            _draw_svg_path(ax, el.get("d", ""), cx, cy, size, color, vb, z=z, lw=lw)
        elif tag == "rect":
            rx = float(el.get("x", 0))
            ry = float(el.get("y", 0))
            rw = float(el.get("width", 0))
            rh = float(el.get("height", 0))
            p0 = _map_pt(rx, ry + rh, cx, cy, size, vb)
            ax.add_patch(
                FancyBboxPatch(
                    p0,
                    rw * (size / vb),
                    rh * (size / vb),
                    boxstyle="round,pad=0.0,rounding_size=0.004",
                    linewidth=lw,
                    facecolor="none",
                    edgecolor=color,
                    zorder=z,
                )
            )


def _viewbox_size(root) -> float:
    vb = root.get("viewBox") or root.get("viewbox") or "0 0 24 24"
    parts = [float(p) for p in re.split(r"[,\s]+", vb.strip()) if p]
    if len(parts) == 4:
        return max(parts[2], parts[3], 1.0)
    return 24.0


def _parse_points(raw: str) -> list[tuple[float, float]]:
    nums = [float(n) for n in re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", raw or "")]
    return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]


def _draw_svg_path(ax, d: str, cx, cy, size, color, vb, *, z=8, lw=1.35) -> None:
    """Stroke an SVG path. Cubic/quadratic/arc commands are linearized."""
    if not d:
        return
    verts, codes = _path_to_mpl(d, cx, cy, size, vb)
    if len(verts) < 2:
        return
    path = MplPath(verts, codes)
    ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, lw=lw, capstyle="round", joinstyle="round", zorder=z))


def _path_to_mpl(d: str, cx, cy, size, vb):
    tokens = re.findall(r"[A-Za-z]|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", d)
    verts = []
    codes = []
    i = 0
    cmd = "M"
    cx_svg, cy_svg = 0.0, 0.0
    start = (0.0, 0.0)

    def take(n):
        nonlocal i
        out = [float(tokens[i + k]) for k in range(n)]
        i += n
        return out

    def emit(x, y, code):
        verts.append(_map_pt(x, y, cx, cy, size, vb))
        codes.append(code)

    while i < len(tokens):
        tok = tokens[i]
        if re.match(r"[A-Za-z]", tok):
            cmd = tok
            i += 1
            if cmd in "Zz":
                emit(start[0], start[1], MplPath.CLOSEPOLY)
            continue
        rel = cmd.islower()
        op = cmd.upper()
        try:
            if op == "M":
                x, y = take(2)
                if rel:
                    x, y = cx_svg + x, cy_svg + y
                cx_svg, cy_svg = x, y
                start = (x, y)
                emit(x, y, MplPath.MOVETO)
                cmd = "l" if rel else "L"
            elif op == "L":
                x, y = take(2)
                if rel:
                    x, y = cx_svg + x, cy_svg + y
                cx_svg, cy_svg = x, y
                emit(x, y, MplPath.LINETO)
            elif op == "H":
                x = take(1)[0]
                x = cx_svg + x if rel else x
                cx_svg = x
                emit(cx_svg, cy_svg, MplPath.LINETO)
            elif op == "V":
                y = take(1)[0]
                y = cy_svg + y if rel else y
                cy_svg = y
                emit(cx_svg, cy_svg, MplPath.LINETO)
            elif op == "C":
                x1, y1, x2, y2, x, y = take(6)
                if rel:
                    x1, y1 = cx_svg + x1, cy_svg + y1
                    x2, y2 = cx_svg + x2, cy_svg + y2
                    x, y = cx_svg + x, cy_svg + y
                emit(x1, y1, MplPath.CURVE4)
                emit(x2, y2, MplPath.CURVE4)
                emit(x, y, MplPath.CURVE4)
                cx_svg, cy_svg = x, y
            elif op == "S":
                x2, y2, x, y = take(4)
                if rel:
                    x2, y2 = cx_svg + x2, cy_svg + y2
                    x, y = cx_svg + x, cy_svg + y
                emit(cx_svg, cy_svg, MplPath.CURVE4)
                emit(x2, y2, MplPath.CURVE4)
                emit(x, y, MplPath.CURVE4)
                cx_svg, cy_svg = x, y
            elif op == "Q":
                x1, y1, x, y = take(4)
                if rel:
                    x1, y1 = cx_svg + x1, cy_svg + y1
                    x, y = cx_svg + x, cy_svg + y
                emit(x1, y1, MplPath.CURVE3)
                emit(x, y, MplPath.CURVE3)
                cx_svg, cy_svg = x, y
            elif op == "A":
                # Approximate an arc as a line to the end point (icons stay readable).
                _rx, _ry, _rot, _laf, _sf, x, y = take(7)
                if rel:
                    x, y = cx_svg + x, cy_svg + y
                cx_svg, cy_svg = x, y
                emit(x, y, MplPath.LINETO)
            else:
                i += 1
        except (IndexError, ValueError):
            break
    return verts, codes
