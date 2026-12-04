"""DDODS visual-language tokens (STYLING_GUIDE.md §2 + Style A/B extras).

Style A is the canonical textbook default (finalized 2026-09-17). Since
2026-12-03 it renders on the ayu night-owl dark palette (see the block below).
The same date locked the **sleek stroke language**: cool-gray hairlines,
soft gray arrows, muted slate titles — never pure-black outlines.
Style B tokens remain for special-case gradient slides.

Original teaching tokens only. Inspired by the public Daily Dose of Data
Science visual language — no third-party artwork is copied.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Iterable, Mapping

from matplotlib import font_manager


class Style(str, Enum):
    """Public DDODS figure styles.

    A — **canonical default** (finalized 2026-09-17): whiteboard, near-white
    paper, rounded pastel wells, cool-gray hairline strokes, soft gray
    arrows, pastel data dots. Geometric Style A — not arty, not black-ink.
    B — special-case gradient slide: full-bleed ``#9C27B0`` → ``#E91E63``,
    glass panels. Opt-in only; not the chapter default.
    """

    A = "A"
    B = "B"

    @classmethod
    def parse(cls, value: "Style | str") -> "Style":
        if isinstance(value, cls):
            return value
        key = str(value).strip().upper().replace("STYLE_", "").replace("-", "")
        aliases = {
            "A": cls.A,
            "WHITEBOARD": cls.A,
            "PAPER": cls.A,
            "B": cls.B,
            "GRADIENT": cls.B,
            "SLIDE": cls.B,
        }
        if key not in aliases:
            raise ValueError(f"Unknown style {value!r}. Use Style.A or Style.B.")
        return aliases[key]


def pick_font(candidates: Iterable[str]) -> str:
    """First installed family from *candidates*, else the last fallback name."""
    names = list(candidates)
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in names:
        if name in available:
            return name
    return names[-1]


FONT_HEADING = pick_font(["Liberation Serif", "DejaVu Serif", "Georgia", "serif"])
FONT_BODY = pick_font(["Inter", "DejaVu Sans", "Liberation Sans", "sans-serif"])
FONT_CODE = pick_font(["JetBrains Mono", "Cascadia Mono", "DejaVu Sans Mono", "monospace"])

# Guide tokens (STYLING_GUIDE.md §2) + illustration-guide pastels.
BG_MINT = "#e8f5e9"
BG_AMBER = "#fff8e1"
BG_BLUE = "#e3f2fd"
BG_LAVENDER = "#f3e5f5"
BG_ROSE = "#fce4ec"
BG_CODE = "#1e1e2e"
BG_HEADER = "#2d2d44"
BG_SIDEBAR = "#1a1a2e"
BG_PRIMARY = "#ffffff"
BG_PAPER = "#FFFEFB"
BG_WARM = "#FAF7F2"
ACCENT_GREEN = "#4caf50"
ACCENT_ORANGE = "#ff9800"
ACCENT_BLUE = "#1976D2"
ACCENT_RED = "#ef5350"
ACCENT_PURPLE = "#7c4dff"

# Sleek Style A ink (finalized 2026-09-17). Never pure black.
TEXT_PRIMARY = "#2C3E50"
TEXT_HEADING = "#2C3E50"
TEXT_MUTED = "#757575"
TEXT_ON_DARK = "#f5f5f5"
STROKE_HAIRLINE = "#D0D5DD"
STROKE_MED = "#B0B8C0"
ARROW_GRAY = "#95A5A6"
ICON_STROKE = "#B0B8C0"
BORDER = STROKE_HAIRLINE
SHADOW_MAX_ALPHA = 0.06
WHITE = "#ffffff"
CORAL = "#E57373"
DATA_BLUE = "#B3D9FF"
GOLD = "#FFE082"
PINK_SOFT = "#F8BBD0"
STYLE_B_PURPLE = "#9C27B0"
STYLE_B_PINK = "#E91E63"
DOTS = ("#B3D9FF", "#C8E6C9", "#FFE0B2", "#E1BEE7", "#FFCDD2", "#B2EBF2")

# --------------------------------------------------------------------------
# Ayu night-owl (dark) Style A — the textbook default from 2026-12-03.
# Decision (Helwyr55, 3 Dec 2026 14:44 GMT): convert Style A and every
# remaining figure to the ayu dark theme so the whole book is consistent.
# This supersedes the 2026-09-17 "Style A is light whiteboard" decision.
# The light values above are kept as LIGHT_* for reference / opt-in reuse.
# Shared with ``graphics/ayu_dark.py`` (data plots, concept diagrams).
# --------------------------------------------------------------------------
THEME = "ayu-dark"
LIGHT = {
    "BG_MINT": BG_MINT, "BG_AMBER": BG_AMBER, "BG_BLUE": BG_BLUE,
    "BG_LAVENDER": BG_LAVENDER, "BG_ROSE": BG_ROSE, "BG_PRIMARY": BG_PRIMARY,
    "BG_PAPER": BG_PAPER, "BG_WARM": BG_WARM, "TEXT_PRIMARY": TEXT_PRIMARY,
    "TEXT_MUTED": TEXT_MUTED, "STROKE_HAIRLINE": STROKE_HAIRLINE,
    "STROKE_MED": STROKE_MED, "ARROW_GRAY": ARROW_GRAY, "WHITE": WHITE,
}
BG_MINT = "#1E3A2E"
BG_AMBER = "#3D3018"
BG_BLUE = "#16304D"
BG_LAVENDER = "#2D2648"
BG_ROSE = "#43222E"
BG_PRIMARY = "#172136"
BG_PAPER = "#0F1626"
BG_WARM = "#0F1626"
ACCENT_GREEN = "#9AD05A"
ACCENT_ORANGE = "#FFB454"
ACCENT_BLUE = "#59A8F0"
ACCENT_RED = "#F07178"
ACCENT_PURPLE = "#B58CF0"
TEXT_PRIMARY = "#E6EDF7"
TEXT_HEADING = "#E6EDF7"
TEXT_MUTED = "#98A5C3"
TEXT_ON_DARK = "#F5F7FB"
STROKE_HAIRLINE = "#34456B"
STROKE_MED = "#4A5E88"
ARROW_GRAY = "#8793B0"
ICON_STROKE = "#8FA3C8"
BORDER = STROKE_HAIRLINE
SHADOW_MAX_ALPHA = 0.18
WHITE = "#1F2C47"          # Style A "white" card fill -> raised navy panel
CORAL = "#B5505A"
DATA_BLUE = "#2F6DA8"
GOLD = "#B8862F"
PINK_SOFT = "#F8BBD0"
DOTS = ("#59A8F0", "#9AD05A", "#FFB454", "#B58CF0", "#F07178", "#5CCFC6")

# Hex strings that must never be Style A stroke defaults.
FORBIDDEN_STROKE_DEFAULTS = frozenset(
    {
        "#000",
        "#000000",
        "black",
        "k",
        "#111",
        "#111111",
        "#0f172a",
        "#1a1a2e",
        "#212121",
        "#6b7280",
    }
)

# Matches graphics.diagram_generator.COLORS (SVG path) + text-on-pastel ink.
# ``border`` is the sleek hairline; ``accent`` is the semantic left-bar / icon hue.
SECTION = {
    "mint": {"bg": BG_MINT, "border": STROKE_HAIRLINE, "accent": ACCENT_GREEN, "text": TEXT_PRIMARY},
    "amber": {"bg": BG_AMBER, "border": STROKE_HAIRLINE, "accent": ACCENT_ORANGE, "text": TEXT_PRIMARY},
    "blue": {"bg": BG_BLUE, "border": STROKE_HAIRLINE, "accent": "#2196f3", "text": TEXT_PRIMARY},
    "lavender": {"bg": BG_LAVENDER, "border": STROKE_HAIRLINE, "accent": ACCENT_PURPLE, "text": TEXT_PRIMARY},
    "rose": {"bg": BG_ROSE, "border": STROKE_HAIRLINE, "accent": ACCENT_RED, "text": TEXT_PRIMARY},
    "gray": {"bg": "#1F2C47", "border": STROKE_HAIRLINE, "accent": STROKE_MED, "text": TEXT_PRIMARY},
}

SEMANTIC_ALIASES = {
    "data": "blue",
    "good": "mint",
    "leak-safe": "mint",
    "success": "mint",
    "bad": "rose",
    "leak": "rose",
    "danger": "rose",
    "warn": "amber",
    "warning": "amber",
    "process": "amber",
    "insight": "lavender",
    "gate": "lavender",
    "info": "blue",
    "neutral": "gray",
    "flow": "gray",
}

BAR_COLORS = {
    "data": DATA_BLUE,
    "train": DATA_BLUE,
    "blue": DATA_BLUE,
    "assess": GOLD,
    "gold": GOLD,
    "amber": GOLD,
    "coral": CORAL,
    "test": CORAL,
    "sealed": CORAL,
    "hold": CORAL,
    "rest": (1.0, 1.0, 1.0, 0.18),
    "empty": (1.0, 1.0, 1.0, 0.18),
}


def resolve_section(name: str) -> dict[str, str]:
    """Resolve a pastel name or semantic alias to ``{bg, border, accent, text}``."""
    key = str(name).strip().lower()
    key = SEMANTIC_ALIASES.get(key, key)
    return SECTION.get(key, SECTION["gray"])


def resolve_accent(name: str) -> str:
    """Semantic accent (left-bar / icon hue) for a pastel or alias."""
    return resolve_section(name).get("accent", STROKE_MED)


def resolve_bar_color(name: str | tuple | list):
    """Resolve a partition-bar color token, or pass through a raw color."""
    if isinstance(name, (tuple, list)):
        return name
    key = str(name).strip().lower()
    if key in BAR_COLORS:
        return BAR_COLORS[key]
    if key in SECTION:
        return SECTION[key]["accent"]
    return name


def is_forbidden_stroke(color: str) -> bool:
    """True when *color* is a retired black / charcoal stroke default."""
    return str(color).strip().lower() in FORBIDDEN_STROKE_DEFAULTS


@dataclass(frozen=True)
class Palette:
    """Immutable token table for chapter authors and the figure API."""

    mint: str = BG_MINT
    amber: str = BG_AMBER
    blue: str = BG_BLUE
    lavender: str = BG_LAVENDER
    rose: str = BG_ROSE
    code: str = BG_CODE
    header: str = BG_HEADER
    sidebar: str = BG_SIDEBAR
    primary: str = BG_PRIMARY
    paper: str = BG_PAPER
    warm: str = BG_WARM
    accent_green: str = ACCENT_GREEN
    accent_orange: str = ACCENT_ORANGE
    accent_blue: str = ACCENT_BLUE
    accent_red: str = ACCENT_RED
    accent_purple: str = ACCENT_PURPLE
    text_primary: str = TEXT_PRIMARY
    text_heading: str = TEXT_HEADING
    text_muted: str = TEXT_MUTED
    text_on_dark: str = TEXT_ON_DARK
    border: str = BORDER
    stroke: str = STROKE_HAIRLINE
    stroke_med: str = STROKE_MED
    icon_stroke: str = ICON_STROKE
    white: str = WHITE
    coral: str = CORAL
    data_blue: str = DATA_BLUE
    arrow: str = ARROW_GRAY
    gold: str = GOLD
    pink_soft: str = PINK_SOFT
    style_b_purple: str = STYLE_B_PURPLE
    style_b_pink: str = STYLE_B_PINK
    shadow_max_alpha: float = SHADOW_MAX_ALPHA
    dots: tuple[str, ...] = field(default=DOTS)
    section: Mapping[str, Mapping[str, str]] = field(default_factory=lambda: SECTION)

    def swatch(self, name: str) -> dict[str, str]:
        return resolve_section(name)

    def as_dict(self) -> dict[str, str]:
        return {
            "--bg-section-mint": self.mint,
            "--bg-section-amber": self.amber,
            "--bg-section-blue": self.blue,
            "--bg-section-lavender": self.lavender,
            "--bg-section-rose": self.rose,
            "--bg-primary": self.primary,
            "--bg-code": self.code,
            "--bg-sidebar": self.sidebar,
            "--accent-green": self.accent_green,
            "--accent-orange": self.accent_orange,
            "--accent-blue": self.accent_blue,
            "--accent-red": self.accent_red,
            "--accent-purple": self.accent_purple,
            "--text-primary": self.text_primary,
            "--text-heading": self.text_heading,
            "--text-muted": self.text_muted,
            "--text-on-dark": self.text_on_dark,
            "--border-light": self.border,
            "--stroke-hairline": self.stroke,
            "--stroke-med": self.stroke_med,
            "--arrow-gray": self.arrow,
            "--icon-stroke": self.icon_stroke,
            "--shadow": f"rgba(0,0,0,{self.shadow_max_alpha:.2f})",
        }


PALETTE = Palette()

MAX_PX = 800
DPI = 100
FIG_W = 8.0
