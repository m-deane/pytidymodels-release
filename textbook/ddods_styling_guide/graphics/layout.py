"""Anti-overlap layout engine for Style A / Style B figures.

Normalized axes coordinates (0–1, origin bottom-left). Placement is recorded
as axis-aligned bounding boxes (AABBs). Text that would intersect another
text box, a reserved chrome band, or an arrow lane is bumped — never drawn
on top of existing ink.

Chapter authors should not call this module directly. ``Canvas`` in
``ddods_figures`` owns a ``LayoutEngine`` and routes ``title`` / ``label`` /
``arrow`` labels through it.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from matplotlib.figure import Figure
from matplotlib.text import Text

# ---------------------------------------------------------------------------
# Hard-rule constants (STYLE_A_CANON.md)
# ---------------------------------------------------------------------------

MIN_GAP_PX = 8
MIN_GUTTER_PX = 10
TITLE_BAND_BOTTOM = 0.86
CAPTION_BAND_TOP = 0.07
MAX_LABEL_WORDS = 6
MAX_LABEL_CHARS = 28
# Display-pixel slack so antialiased glyph boxes that merely *touch* do not fail.
OVERLAP_PIXEL_TOLERANCE = 1.25


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AABB:
    """Axis-aligned box in a caller-chosen coordinate system."""

    x0: float
    y0: float
    x1: float
    y1: float
    kind: str = "text"
    label: str = ""

    def __post_init__(self) -> None:
        x0, x1 = min(self.x0, self.x1), max(self.x0, self.x1)
        y0, y1 = min(self.y0, self.y1), max(self.y0, self.y1)
        object.__setattr__(self, "x0", x0)
        object.__setattr__(self, "x1", x1)
        object.__setattr__(self, "y0", y0)
        object.__setattr__(self, "y1", y1)

    @property
    def width(self) -> float:
        return self.x1 - self.x0

    @property
    def height(self) -> float:
        return self.y1 - self.y0

    @property
    def cx(self) -> float:
        return (self.x0 + self.x1) / 2

    @property
    def cy(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def area(self) -> float:
        return max(self.width, 0.0) * max(self.height, 0.0)

    def intersects(self, other: "AABB", gap: float = 0.0) -> bool:
        """True when the boxes overlap after expanding each by *gap*/2."""
        g = gap / 2.0
        return not (
            self.x1 + g <= other.x0 - g
            or other.x1 + g <= self.x0 - g
            or self.y1 + g <= other.y0 - g
            or other.y1 + g <= self.y0 - g
        )

    def contains(self, other: "AABB", pad: float = 0.0) -> bool:
        return (
            other.x0 >= self.x0 + pad
            and other.y0 >= self.y0 + pad
            and other.x1 <= self.x1 - pad
            and other.y1 <= self.y1 - pad
        )

    def intersection_area(self, other: "AABB") -> float:
        x0 = max(self.x0, other.x0)
        y0 = max(self.y0, other.y0)
        x1 = min(self.x1, other.x1)
        y1 = min(self.y1, other.y1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return (x1 - x0) * (y1 - y0)

    def shifted(self, dx: float, dy: float) -> "AABB":
        return AABB(
            self.x0 + dx,
            self.y0 + dy,
            self.x1 + dx,
            self.y1 + dy,
            kind=self.kind,
            label=self.label,
        )

    def expanded(self, g: float) -> "AABB":
        return AABB(
            self.x0 - g,
            self.y0 - g,
            self.x1 + g,
            self.y1 + g,
            kind=self.kind,
            label=self.label,
        )

    def clipped_to_unit(self) -> "AABB":
        return AABB(
            max(0.0, self.x0),
            max(0.0, self.y0),
            min(1.0, self.x1),
            min(1.0, self.y1),
            kind=self.kind,
            label=self.label,
        )


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


@dataclass
class LayoutEngine:
    """Reserved bands + collision-aware text placement in axes fraction."""

    fig_w_in: float = 8.0
    fig_h_in: float = 5.0
    dpi: float = 100.0
    min_gap_px: float = MIN_GAP_PX
    boxes: list[AABB] = field(default_factory=list)
    title_band: AABB | None = None
    caption_band: AABB | None = None

    @property
    def gap_x(self) -> float:
        return self.min_gap_px / max(self.fig_w_in * self.dpi, 1.0)

    @property
    def gap_y(self) -> float:
        return self.min_gap_px / max(self.fig_h_in * self.dpi, 1.0)

    def reserve_title_band(self, y_min: float = TITLE_BAND_BOTTOM) -> AABB:
        band = AABB(0.0, y_min, 1.0, 1.0, kind="chrome", label="title-band")
        self.title_band = band
        self.boxes.append(band)
        return band

    def reserve_caption_band(self, y_max: float = CAPTION_BAND_TOP) -> AABB:
        band = AABB(0.0, 0.0, 1.0, y_max, kind="chrome", label="caption-band")
        self.caption_band = band
        self.boxes.append(band)
        return band

    def reserve_shape(self, x: float, y: float, w: float, h: float, label: str = "") -> AABB:
        box = AABB(x, y, x + w, y + h, kind="shape", label=label)
        self.boxes.append(box)
        return box

    def reserve_arrow_lane(self, x0: float, y0: float, x1: float, y1: float, pad: float = 0.012) -> AABB:
        box = AABB(
            min(x0, x1) - pad,
            min(y0, y1) - pad,
            max(x0, x1) + pad,
            max(y0, y1) + pad,
            kind="arrow",
            label="arrow-lane",
        )
        self.boxes.append(box)
        return box

    def estimate_text_box(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float = 10.0,
        ha: str = "center",
        va: str = "center",
        kind: str = "text",
    ) -> AABB:
        lines = [ln for ln in str(text).splitlines() if ln] or [""]
        n_chars = max(len(ln) for ln in lines)
        n_lines = len(lines)
        # fontsize (pt) → inches → axes fraction. 0.52 em is a conservative
        # average advance for Inter / Liberation Sans.
        char_w = (size / 72.0) * 0.54 / max(self.fig_w_in, 0.1)
        line_h = (size / 72.0) * 1.22 / max(self.fig_h_in, 0.1)
        w = max(n_chars * char_w, char_w * 2)
        h = max(n_lines * line_h, line_h)
        if ha == "left":
            x0 = x
        elif ha == "right":
            x0 = x - w
        else:
            x0 = x - w / 2
        if va == "bottom":
            y0 = y
        elif va == "top":
            y0 = y - h
        else:
            y0 = y - h / 2
        return AABB(x0, y0, x0 + w, y0 + h, kind=kind, label=" ".join(lines)[:80])

    def collides(self, box: AABB, *, ignore_kinds: Sequence[str] = ()) -> AABB | None:
        """Return the first conflicting box, or ``None``."""
        gap = (self.gap_x + self.gap_y) / 2
        for other in self.boxes:
            if other.kind in ignore_kinds:
                continue
            if other.kind == "shape" and box.kind in {"text", "title", "caption"}:
                # Ink whose centre sits inside a well belongs there — estimated
                # glyph boxes are allowed to graze the rounded corner.
                centre_inside = other.x0 <= box.cx <= other.x1 and other.y0 <= box.cy <= other.y1
                if centre_inside:
                    continue
                if box.intersects(other):
                    return other
                continue
            if other.kind == "chrome" and box.kind in {"title", "caption"}:
                # Title/caption *belong* in their reserved bands.
                continue
            if box.intersects(other, gap=gap):
                return other
        return None

    def _reflow(self, box: AABB) -> AABB:
        """Bump down, then up, then sideways until the box is free or exhausted."""
        steps = (
            [(0.0, -self.gap_y * k) for k in range(1, 14)]
            + [(0.0, self.gap_y * k) for k in range(1, 10)]
            + [(self.gap_x * k, 0.0) for k in range(1, 8)]
            + [(-self.gap_x * k, 0.0) for k in range(1, 8)]
        )
        for dx, dy in steps:
            candidate = box.shifted(dx, dy).clipped_to_unit()
            if candidate.width < 0.01 or candidate.height < 0.005:
                continue
            if self.collides(candidate) is None:
                return candidate
        return box.clipped_to_unit()

    def place_text(
        self,
        x: float,
        y: float,
        text: str,
        *,
        size: float = 10.0,
        ha: str = "center",
        va: str = "center",
        kind: str = "text",
        reflow: bool = True,
    ) -> AABB:
        """Record a text box. Bump on collision when *reflow* is true."""
        box = self.estimate_text_box(x, y, text, size=size, ha=ha, va=va, kind=kind)
        if reflow and self.collides(box) is not None:
            box = self._reflow(box)
        self.boxes.append(box)
        return box

    def overlapping_text_pairs(self) -> list[tuple[AABB, AABB]]:
        """Pairs of recorded text-like boxes whose AABBs intersect."""
        texts = [b for b in self.boxes if b.kind in {"text", "title", "caption"}]
        hits: list[tuple[AABB, AABB]] = []
        gap = (self.gap_x + self.gap_y) / 2
        for i, a in enumerate(texts):
            for b in texts[i + 1 :]:
                if a.intersects(b, gap=gap):
                    hits.append((a, b))
        return hits


# ---------------------------------------------------------------------------
# Text wrapping
# ---------------------------------------------------------------------------


def wrap_label(text: str, max_chars: int = MAX_LABEL_CHARS) -> str:
    """Wrap a short label. Empty input stays empty."""
    raw = " ".join(str(text).split())
    if not raw:
        return ""
    return "\n".join(textwrap.wrap(raw, width=max(8, int(max_chars))))


def wrap_body(text: str, max_chars: int = 72) -> str:
    raw = " ".join(str(text).split())
    if not raw:
        return ""
    return "\n".join(textwrap.wrap(raw, width=max(16, int(max_chars))))


# ---------------------------------------------------------------------------
# Matplotlib renderer inspection (tests + save-time audit)
# ---------------------------------------------------------------------------


def _renderer(fig: Figure):
    canvas = fig.canvas
    draw = getattr(canvas, "draw", None)
    if callable(draw):
        draw()
    getter = getattr(canvas, "get_renderer", None)
    if callable(getter):
        return getter()
    # Agg fallback used by some backends.
    return getattr(canvas, "renderer", None)


def iter_text_artists(fig: Figure) -> list[Text]:
    artists: list[Text] = []
    for ax in fig.axes:
        artists.extend(t for t in ax.texts if str(t.get_text()).strip())
    for t in getattr(fig, "texts", []) or []:
        if isinstance(t, Text) and str(t.get_text()).strip():
            artists.append(t)
    return artists


def collect_text_aabbs(fig: Figure) -> list[AABB]:
    """Display-pixel AABBs for every non-empty ``Text`` artist on *fig*."""
    renderer = _renderer(fig)
    if renderer is None:
        return []
    boxes: list[AABB] = []
    for text in iter_text_artists(fig):
        extent = text.get_window_extent(renderer=renderer)
        boxes.append(
            AABB(
                float(extent.x0),
                float(extent.y0),
                float(extent.x1),
                float(extent.y1),
                kind="text",
                label=str(text.get_text()).replace("\n", " ")[:80],
            )
        )
    return boxes


def find_text_overlaps(
    fig: Figure,
    *,
    tolerance_px: float = OVERLAP_PIXEL_TOLERANCE,
) -> list[tuple[str, str, float]]:
    """Return ``(label_a, label_b, intersection_px²)`` for overlapping texts.

    Boxes are shrunk by *tolerance_px* so hairline glyph-box touches (descenders
    grazing a neighbouring label) are not treated as collisions.
    """
    boxes = [b.expanded(-tolerance_px) for b in collect_text_aabbs(fig)]
    hits: list[tuple[str, str, float]] = []
    for i, a in enumerate(boxes):
        if a.width <= 0 or a.height <= 0:
            continue
        for b in boxes[i + 1 :]:
            if b.width <= 0 or b.height <= 0:
                continue
            area = a.intersection_area(b)
            if area > 1.0:
                hits.append((a.label, b.label, area))
    return hits


def assert_no_text_overlap(fig: Figure, *, context: str = "figure") -> None:
    hits = find_text_overlaps(fig)
    if hits:
        detail = "; ".join(f"{a!r} ∩ {b!r} ({area:.1f}px²)" for a, b, area in hits[:8])
        raise AssertionError(f"{context}: overlapping text — {detail}")


def normalize_heading(text: str) -> str:
    """Strip numbering / punctuation so '3. Callout stack' == 'Callout stack'."""
    raw = " ".join(str(text).replace("—", " ").replace("–", " ").split()).casefold()
    parts = raw.split(None, 1)
    if parts and parts[0].rstrip(".").isdigit():
        raw = parts[1] if len(parts) > 1 else ""
    return raw.strip(" .:-")


def figure_text_blob(fig: Figure) -> str:
    return "\n".join(str(t.get_text()) for t in iter_text_artists(fig))


def heading_collision(fig: Figure, page_heading: str) -> bool:
    """True when any figure text equals the embedding page H2 (normalized)."""
    target = normalize_heading(page_heading)
    if not target:
        return False
    for artist in iter_text_artists(fig):
        if normalize_heading(artist.get_text()) == target:
            return True
    return False


def preview_headings_from_markdown(markdown: str) -> dict[str, str]:
    """Map ``NN-stem`` image filenames in a preview page to the preceding H2."""
    heading = ""
    mapping: dict[str, str] = {}
    for line in markdown.splitlines():
        if line.startswith("## ") or line.startswith("### "):
            heading = line.lstrip("#").strip()
            continue
        if heading and "ddods-style-preview/" in line and ".png" in line:
            start = line.rfind("/")
            end = line.rfind(".png")
            if start != -1 and end > start:
                stem = line[start + 1 : end]
                mapping[stem] = heading
    return mapping


def overlapping_pairs(boxes: Iterable[AABB], gap: float = 0.0) -> list[tuple[AABB, AABB]]:
    """Synthetic-fixture helper: every intersecting pair in *boxes*."""
    seq = list(boxes)
    hits: list[tuple[AABB, AABB]] = []
    for i, a in enumerate(seq):
        for b in seq[i + 1 :]:
            if a.intersects(b, gap=gap):
                hits.append((a, b))
    return hits
