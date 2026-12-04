"""DDODS ayu night-owl theme for textbook figures (dark navy + amber/teal/purple).

One place for the colours, matplotlib rcParams and savefig settings used by the
data-plot and diagram generator scripts. Import it, call ``apply()`` once, and
draw with ``COLORS`` (a drop-in for the ``COLORS`` dicts the concept-diagram
scripts used to define) or the ``AYU_*`` constants.

Solid-fill accents are deliberately mid-tone so white labels stay readable on
them (WCAG AA >= 4.5:1 against #FFFFFF is *not* required for the big bold box
labels, but every accent is >= 3:1). Plain lines and markers use the same hues.
"""
from __future__ import annotations

import matplotlib as mpl

AYU_BG = "#0F1626"        # page / figure background (dark navy)
AYU_PANEL = "#172136"     # cards, axes background
AYU_PANEL_HI = "#1F2C47"  # raised panel
AYU_GRID = "#26334F"
AYU_BORDER = "#34456B"
AYU_TEXT = "#E6EDF7"
AYU_MUTED = "#98A5C3"

AYU_AMBER = "#E8A33D"
AYU_TEAL = "#2BA7A0"
AYU_PURPLE = "#9A72D6"
AYU_BLUE = "#4A93D9"
AYU_GREEN = "#6FA83F"
AYU_CORAL = "#D9606A"

# Drop-in replacement for the per-script COLORS dicts in textbook-site/scripts.
COLORS = {
    "teal": AYU_TEAL, "coral": AYU_CORAL,
    "green": AYU_GREEN, "blue": AYU_BLUE,
    "purple": AYU_PURPLE, "amber": AYU_AMBER,
    "gray": "#8793B0", "dark": AYU_TEXT,
    "light_blue": "#173553", "light_red": "#4A2431",
    "light_green": "#223F2B", "light_teal": "#16403F",
    "light_purple": "#33284F", "light_amber": "#4A3818",
    "white": "#FFFFFF", "off_white": AYU_PANEL,
}

# Categorical cycle for data plots: amber, teal, purple, blue, coral, green.
CYCLE = ["#FFB454", "#5CCFC6", "#B58CF0", "#59A8F0", "#F07178", "#9AD05A"]

SAVEFIG_KWARGS = {"dpi": 150, "bbox_inches": "tight", "pad_inches": 0.3,
                  "facecolor": AYU_BG}


def apply() -> None:
    """Install the ayu-dark rcParams (idempotent)."""
    mpl.rcParams.update({
        "axes.prop_cycle": mpl.cycler(color=CYCLE),
        "figure.facecolor": AYU_BG, "savefig.facecolor": AYU_BG,
        "axes.facecolor": AYU_PANEL, "axes.edgecolor": AYU_BORDER,
        "axes.labelcolor": AYU_TEXT, "axes.titlecolor": AYU_TEXT,
        "axes.titleweight": "bold", "axes.titlesize": 14, "axes.labelsize": 11,
        "text.color": AYU_TEXT, "xtick.color": AYU_MUTED, "ytick.color": AYU_MUTED,
        "xtick.labelsize": 10, "ytick.labelsize": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": AYU_GRID, "grid.linewidth": 0.8,
        "grid.alpha": 1.0, "axes.axisbelow": True,
        "legend.frameon": True, "legend.facecolor": AYU_PANEL_HI,
        "legend.edgecolor": AYU_BORDER, "legend.labelcolor": AYU_TEXT,
        "legend.fontsize": 10,
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "DejaVu Sans", "Liberation Sans", "sans-serif"],
        "savefig.dpi": 150, "figure.dpi": 100,
    })
    install_savefig_hook()


def fill(color):
    """Box fill: a solid fill that would be the (light) text colour becomes a
    raised navy panel, so white labels stay readable on 'dark' boxes."""
    return AYU_BORDER if color == AYU_TEXT else color


# --------------------------------------------------------------------------
# Re-theming of figures built by library plot helpers and older light-theme
# scripts (hard-coded white axes, pastel boxes, black text, light colormaps).
# --------------------------------------------------------------------------
import colorsys  # noqa: E402

from matplotlib.colors import LinearSegmentedColormap  # noqa: E402


def _rgba(color):
    return mpl.colors.to_rgba(color)


def _lum(color) -> float:
    r, g, b, _ = _rgba(color)
    return 0.299 * r + 0.587 * g + 0.114 * b


def _is_dark(color, cutoff=0.32) -> bool:
    try:
        return _lum(color) < cutoff
    except (ValueError, TypeError):
        return False


def _is_light(color, cutoff=0.93) -> bool:
    try:
        return _lum(color) > cutoff
    except (ValueError, TypeError):
        return False


def _hsv(color):
    r, g, b, a = _rgba(color)
    h, s_, v = colorsys.rgb_to_hsv(r, g, b)
    return h, s_, v, a


def _pastel(color, lum_cut=0.75, sat_cut=0.42) -> bool:
    """Near-white or pastel fill (bright accents such as amber are kept)."""
    try:
        rgba = _rgba(color)
    except (ValueError, TypeError):
        return False
    return rgba[3] > 0 and _lum(rgba) > lum_cut and _hsv(rgba)[1] < sat_cut


def dark_tint(color):
    """Pastel / white fill -> hue-preserving dark navy tint (keeps alpha)."""
    h, s_, v, a = _hsv(color)
    if s_ < 0.04:
        return (*_rgba(AYU_PANEL_HI)[:3], a)
    r, g, b = colorsys.hsv_to_rgb(h, min(1.0, 0.45 + s_ * 1.2), 0.32)
    return (r, g, b, a)


def light_ink(color, text: bool = False):
    """Dark text / line -> readable light ink, keeping a saturated hue.

    Text gets a paler tint (>= 7:1 on the navy page) than lines and edges.
    """
    h, s_, v, a = _hsv(color)
    if s_ < 0.22:
        return (*_rgba(AYU_TEXT if _lum(color) < 0.32 else AYU_MUTED)[:3], a)
    if text:
        r, g, b = colorsys.hsv_to_rgb(h, min(s_, 0.38), 0.98)
    else:
        r, g, b = colorsys.hsv_to_rgb(h, min(s_, 0.65), 0.93)
    return (r, g, b, a)


# Colormaps whose low end (or centre) is near-white disappear on navy.
_SEQ_HUES = {
    "Blues": "#59A8F0", "PuBu": "#59A8F0", "GnBu": "#5CCFC6", "BuGn": "#5CCFC6",
    "YlGnBu": "#5CCFC6", "Greens": "#9AD05A", "YlGn": "#9AD05A",
    "Oranges": "#FFB454", "YlOrBr": "#FFB454", "YlOrRd": "#FFB454", "OrRd": "#F07178",
    "Reds": "#F07178", "Purples": "#B58CF0", "BuPu": "#B58CF0", "RdPu": "#B58CF0",
    "PuRd": "#F07178", "Greys": "#C8D2E6", "binary": "#C8D2E6", "gray_r": "#C8D2E6",
}
_DIVERGING = {"RdBu", "coolwarm", "bwr", "RdYlGn", "RdYlBu", "PiYG", "PRGn", "BrBG",
              "seismic", "PuOr", "RdGy", "Spectral"}


def seq_cmap(hue: str, name: str = "ayu_seq"):
    """Navy -> accent -> pale accent; readable on the navy page."""
    h, s_, v, _ = _hsv(hue)
    pale = colorsys.hsv_to_rgb(h, s_ * 0.35, 0.98)
    return LinearSegmentedColormap.from_list(name, [AYU_PANEL_HI, hue, pale])


def div_cmap(name: str = "ayu_div", low: str = "#F07178", high: str = "#5CCFC6"):
    """Coral <- navy centre -> teal diverging map."""
    return LinearSegmentedColormap.from_list(name, [low, AYU_PANEL_HI, high])


AYU_HEAT = seq_cmap("#FFB454", "ayu_heat")    # default sequential heatmap
AYU_DIV = div_cmap()


def ayu_cmap_for(cmap):
    """Map a light-ended matplotlib colormap to an ayu equivalent (or None)."""
    name = getattr(cmap, "name", str(cmap))
    rev = name.endswith("_r")
    base = name[:-2] if rev else name
    if base in _DIVERGING:
        lo, hi = ("#F07178", "#5CCFC6")
        if base in {"RdYlGn", "PiYG", "PRGn", "BrBG"}:
            lo, hi = "#F07178", "#9AD05A"
        if rev:
            lo, hi = hi, lo
        return div_cmap(f"ayu_{name}", lo, hi)
    if base in _SEQ_HUES:
        cm = seq_cmap(_SEQ_HUES[base], f"ayu_{name}")
        return cm.reversed() if rev else cm
    if name.startswith("ayu_"):
        return None
    # Any other custom map whose low end is near-white.
    try:
        lo = cmap(0.0)
        if _lum(lo) > 0.85:
            return seq_cmap(mpl.colors.to_hex(cmap(1.0)), f"ayu_{name}")
    except Exception:  # noqa: BLE001
        return None
    return None


def retheme(fig) -> None:
    """Recolour an already-drawn matplotlib figure to the ayu night-owl theme.

    Idempotent. Near-white backgrounds become navy, pastel boxes become
    hue-preserving dark tints, dark text and lines become light ink, and
    light-ended colormaps (Blues, RdBu, ...) become ayu navy-based maps.
    Saturated data colours are kept.
    """
    from matplotlib import patheffects
    from matplotlib.collections import PathCollection, PolyCollection, QuadMesh

    fig.patch.set_facecolor(AYU_BG)
    for t in fig.texts:
        if _lum(t.get_color()) < 0.6:
            t.set_color(light_ink(t.get_color(), text=True))
    for ax in fig.axes:
        meshes = list(ax.images) + [c for c in ax.collections if isinstance(c, QuadMesh)]
        for m in meshes:
            new = ayu_cmap_for(m.get_cmap())
            if new is not None:
                m.set_cmap(new)
        if meshes:
            ax.grid(False)
        if _is_light(ax.get_facecolor(), 0.85):
            ax.set_facecolor(AYU_PANEL if ax.axison else AYU_BG)
        for sp in ax.spines.values():
            sp.set_edgecolor(AYU_BORDER)
        ax.tick_params(colors=AYU_MUTED, which="both")
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            if _lum(lbl.get_color()) < 0.6:
                lbl.set_color(AYU_MUTED)
        for lbl in (ax.xaxis.label, ax.yaxis.label):
            lbl.set_color(AYU_TEXT)
        for t in (ax.title, ax._left_title, ax._right_title):
            t.set_color(AYU_TEXT)
        for line in ax.xaxis.get_gridlines() + ax.yaxis.get_gridlines():
            line.set_color(AYU_GRID)
        for t in ax.texts:
            if meshes:
                # Heatmap annotations: light ink with a navy halo reads on any cell.
                t.set_color(AYU_TEXT)
                t.set_path_effects([patheffects.withStroke(linewidth=2.2, foreground=AYU_BG)])
            elif _lum(t.get_color()) < 0.6:
                t.set_color(light_ink(t.get_color(), text=True))
            bb = t.get_bbox_patch()
            if bb is not None:
                if _pastel(bb.get_facecolor()):
                    bb.set_facecolor(dark_tint(bb.get_facecolor()))
                if _is_dark(bb.get_edgecolor(), 0.45):
                    bb.set_edgecolor(AYU_BORDER)
        for ln in ax.lines:
            if _is_dark(ln.get_color(), 0.35):
                ln.set_color(light_ink(ln.get_color()))
            mfc = ln.get_markerfacecolor()
            if isinstance(mfc, str) and mfc not in ("none", "auto") and _is_light(mfc, 0.93):
                ln.set_markerfacecolor(AYU_PANEL_HI)
        for p in ax.patches:
            fc = p.get_facecolor()
            if _pastel(fc):
                p.set_facecolor(dark_tint(fc))
            ec = p.get_edgecolor()
            if ec[3] > 0 and _is_dark(ec, 0.35):
                p.set_edgecolor(light_ink(ec) if _hsv(ec)[1] > 0.22 else AYU_BORDER)
        for c in ax.collections:
            if isinstance(c, QuadMesh) or c in meshes:
                continue
            try:
                fcs = c.get_facecolor()
                if len(fcs) and isinstance(c, (PolyCollection,)) and all(_pastel(f, 0.85) for f in fcs):
                    c.set_facecolor([dark_tint(f) for f in fcs])
                ecs = c.get_edgecolor()
                if len(ecs) and not isinstance(c, PathCollection) and all(_is_dark(e, 0.3) for e in ecs):
                    c.set_edgecolor([light_ink(e) for e in ecs])
            except Exception:  # noqa: BLE001
                pass
        leg = ax.get_legend()
        if leg is not None:
            fr = leg.get_frame()
            fr.set_facecolor(AYU_PANEL_HI)
            fr.set_edgecolor(AYU_BORDER)
            for t in leg.get_texts():
                t.set_color(AYU_TEXT)
            if leg.get_title() is not None:
                leg.get_title().set_color(AYU_TEXT)
    for leg in getattr(fig, "legends", []):
        leg.get_frame().set_facecolor(AYU_PANEL_HI)
        leg.get_frame().set_edgecolor(AYU_BORDER)
        for t in leg.get_texts():
            t.set_color(AYU_TEXT)


_orig_savefig = None


def install_savefig_hook() -> None:
    """Make every ``Figure.savefig`` retheme the figure first.

    Since 2026-12-03 this also covers Style A / axis-off diagrams: the
    ddods engine draws them dark natively, and retheme() is a no-op on
    already-dark artists.
    """
    global _orig_savefig
    from matplotlib.figure import Figure
    if _orig_savefig is not None:
        return
    _orig_savefig = Figure.savefig

    def _savefig(self, *args, **kwargs):
        retheme(self)
        kwargs["facecolor"] = AYU_BG
        return _orig_savefig(self, *args, **kwargs)

    Figure.savefig = _savefig
