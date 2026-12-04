"""
Theme presets for the Dash dashboard, mirroring the React dashboard.

Source of truth is ``react-dashboard/frontend/src/theme/presets.ts``. The token
values here are copied from it and a parity test (see
``tests/test_visualize/test_dash/test_theme_presets_parity.py``) fails when the
two drift apart. ``bp`` is a neutral placeholder pending confirmation, not a
brand palette.

The preset system is opt-in. ``create_dashboard(theme_system="presets")`` or the
``PY_TIDYMODELS_DASH_THEME_SYSTEM`` environment variable turns it on; the
default ``"legacy"`` keeps the original ``emerald_dark`` / ``light`` toggle
untouched.

Run ``python -m py_visualize.dash.theme_presets`` to regenerate
``assets/theme_presets.css`` from these tokens.
"""

import os
import re
import warnings
from pathlib import Path
from typing import Any, Dict, Optional

THEME_SYSTEM_ENV_VAR = "PY_TIDYMODELS_DASH_THEME_SYSTEM"
THEME_SYSTEMS = ("legacy", "presets")
DEFAULT_THEME_SYSTEM = "legacy"
DEFAULT_PRESET = "dark"

PRESET_CSS_PATH = Path(__file__).parent / "assets" / "theme_presets.css"

_DARK_TOKENS: Dict[str, str] = {
    "background": "#0f172a",
    "surface": "#1e293b",
    "surface2": "#334155",
    "on_surface": "#e2e8f0",
    "on_surface_muted": "#cbd5e1",
    "muted": "#b8c5d6",
    "border": "#334155",
    "border_strong": "#475569",
    "primary": "#10b981",
    "on_primary": "#0f172a",
    "primary_hover": "#34d399",
    "accent_text": "#34d399",
    "header_bg": "#047857",
    "header_text": "#ffffff",
    "chart_text": "#e2e8f0",
    "chart_grid": "#334155",
    "chart_grid_light": "#475569",
    "chart_legend_bg": "rgba(15, 23, 42, 0.95)",
    "chart_accent": "#10b981",
}

_LIGHT_TOKENS: Dict[str, str] = {
    "background": "#f8fafc",
    "surface": "#ffffff",
    "surface2": "#f1f5f9",
    "on_surface": "#1e293b",
    "on_surface_muted": "#475569",
    "muted": "#546274",
    "border": "#e2e8f0",
    "border_strong": "#cbd5e1",
    "primary": "#059669",
    "on_primary": "#0f172a",
    "primary_hover": "#10b981",
    "accent_text": "#047857",
    "header_bg": "#047857",
    "header_text": "#ffffff",
    "chart_text": "#1e293b",
    "chart_grid": "#e2e8f0",
    "chart_grid_light": "#cbd5e1",
    "chart_legend_bg": "rgba(255, 255, 255, 0.95)",
    "chart_accent": "#059669",
}

# Neutral placeholder derived from the light preset. Not a brand palette.
_BP_TOKENS: Dict[str, str] = {
    "background": "#f4f4f5",
    "surface": "#ffffff",
    "surface2": "#e4e4e7",
    "on_surface": "#18181b",
    "on_surface_muted": "#3f3f46",
    "muted": "#52525b",
    "border": "#d4d4d8",
    "border_strong": "#a1a1aa",
    "primary": "#3f3f46",
    "on_primary": "#fafafa",
    "primary_hover": "#27272a",
    "accent_text": "#3f3f46",
    "header_bg": "#27272a",
    "header_text": "#fafafa",
    "chart_text": "#18181b",
    "chart_grid": "#d4d4d8",
    "chart_grid_light": "#a1a1aa",
    "chart_legend_bg": "rgba(255, 255, 255, 0.95)",
    "chart_accent": "#3f3f46",
}

DASHBOARD_PRESETS: Dict[str, Dict[str, Any]] = {
    "dark": {
        "label": "Dark",
        "mode": "dark",
        "pending_confirmation": False,
        "tokens": _DARK_TOKENS,
    },
    "light": {
        "label": "Light",
        "mode": "light",
        "pending_confirmation": False,
        "tokens": _LIGHT_TOKENS,
    },
    "bp": {
        "label": "BP (pending confirmation)",
        "mode": "light",
        "pending_confirmation": True,
        "tokens": _BP_TOKENS,
    },
}


def resolve_theme_system(theme_system: Optional[str] = None) -> str:
    """Resolve the theme system: explicit argument, then env var, then ``legacy``."""
    value = theme_system if theme_system is not None else os.environ.get(THEME_SYSTEM_ENV_VAR)
    if value is None or value == "":
        return DEFAULT_THEME_SYSTEM
    value = value.strip().lower()
    if value not in THEME_SYSTEMS:
        raise ValueError(f"Unknown theme_system '{value}'. Available: {list(THEME_SYSTEMS)}")
    return value


def get_preset(preset_id: Optional[str]) -> Dict[str, Any]:
    """Return a preset by id. Unknown ids warn and fall back to ``dark``."""
    if preset_id in DASHBOARD_PRESETS:
        return DASHBOARD_PRESETS[preset_id]
    warnings.warn(
        f"Unknown dashboard preset '{preset_id}'. "
        f"Available: {list(DASHBOARD_PRESETS)}. Using '{DEFAULT_PRESET}'.",
        UserWarning,
        stacklevel=2,
    )
    return DASHBOARD_PRESETS[DEFAULT_PRESET]


def preset_to_legacy_theme(preset_id: Optional[str]) -> str:
    """Map a preset to the legacy theme name the existing callbacks understand.

    Server callbacks and component helpers branch on ``'emerald_dark'`` versus
    anything else. Dark-mode presets map to ``'emerald_dark'`` and light-mode
    presets to ``'light'`` so those code paths keep working unchanged.
    """
    return "emerald_dark" if get_preset(preset_id)["mode"] == "dark" else "light"


def get_preset_colors(preset_id: Optional[str]) -> Dict[str, str]:
    """Return preset tokens as a ``get_colors``-style dict (``bg_primary`` etc.)."""
    from py_visualize.dash.themes import DASHBOARD_THEMES

    t = get_preset(preset_id)["tokens"]
    # The React token set has no status colours; reuse the legacy dark theme's.
    status = {
        k: DASHBOARD_THEMES["emerald_dark"]["colors"][k]
        for k in ("warning", "error", "info", "success")
    }
    return {
        **status,
        "bg_primary": t["background"],
        "bg_secondary": t["surface"],
        "bg_tertiary": t["surface"],
        "text_primary": t["on_surface"],
        "text_secondary": t["on_surface_muted"],
        "text_dim": t["muted"],
        "accent": t["primary"],
        "accent_light": t["primary_hover"],
        "accent_dark": t["header_bg"],
        "border": t["border"],
        "grid": t["chart_grid"],
        "card_bg": t["surface"],
        "hover": t["surface2"],
        "header_gradient_start": t["header_bg"],
        "header_gradient_end": t["header_bg"],
    }


def get_preset_plotly_layout(preset_id: Optional[str]) -> Dict[str, Any]:
    """Layout properties that colour a Plotly figure from a preset's chart tokens."""
    t = get_preset(preset_id)["tokens"]
    axis = {
        "gridcolor": t["chart_grid"],
        "linecolor": t["chart_grid"],
        "tickcolor": t["chart_text"],
        "tickfont": {"color": t["chart_text"]},
    }
    return {
        "paper_bgcolor": t["background"],
        "plot_bgcolor": t["surface"],
        "font": {"color": t["chart_text"]},
        "xaxis": dict(axis),
        "yaxis": dict(axis),
        "legend": {
            "bgcolor": t["chart_legend_bg"],
            "bordercolor": t["border"],
            "font": {"color": t["chart_text"]},
        },
        "hoverlabel": {
            "bgcolor": t["chart_legend_bg"],
            "bordercolor": t["chart_accent"],
            "font": {"color": t["chart_text"]},
        },
    }


def apply_preset_to_figure(fig, preset_id: Optional[str]):
    """Colour a Plotly figure from a preset. Returns the figure for chaining."""
    fig.update_layout(**get_preset_plotly_layout(preset_id))
    return fig


def get_client_preset_payload() -> Dict[str, Dict[str, Any]]:
    """JSON-serialisable payload for the browser (``dcc.Store`` ``preset-tokens``).

    Keeps every colour in this module so the JavaScript carries no hex values.
    """
    return {
        pid: {
            "mode": p["mode"],
            "pending_confirmation": p["pending_confirmation"],
            "legacy_theme": preset_to_legacy_theme(pid),
            "layout": get_preset_plotly_layout(pid),
        }
        for pid, p in DASHBOARD_PRESETS.items()
    }


def _kebab(name: str) -> str:
    return name.replace("surface2", "surface-2").replace("_", "-")


# Legacy ``style.css`` custom properties re-pointed at preset tokens.
_LEGACY_VAR_MAP = (
    ("--bg-primary", "background"),
    ("--bg-secondary", "surface"),
    ("--bg-tertiary", "surface"),
    ("--header-emerald", "header_bg"),
    ("--header-emerald-dark", "header_bg"),
    ("--accent-emerald", "primary"),
    ("--accent-emerald-light", "primary_hover"),
    ("--text-primary", "on_surface"),
    ("--text-secondary", "on_surface_muted"),
    ("--text-dim", "muted"),
    ("--border-color", "border"),
    ("--grid-color", "chart_grid"),
    ("--hover-bg", "surface2"),
)

# Structural overrides. Colours come only from custom properties above.
_STATIC_RULES = """
html[data-theme-preset] body {
    background-color: var(--background) !important;
    color: var(--on-surface) !important;
}
html[data-theme-preset] body .dashboard-container {
    background-color: var(--background);
}
html[data-theme-preset] body .header-banner {
    background: var(--header-bg);
    border: 1px solid var(--border);
    box-shadow: none;
}
html[data-theme-preset] body .dashboard-title,
html[data-theme-preset] body .header-subtitle,
html[data-theme-preset] body .brand-text {
    color: var(--header-text);
}
html[data-theme-preset] body .header-icon,
html[data-theme-preset] body .brand-badge {
    background: transparent;
    border: 1px solid var(--header-text);
}
html[data-theme-preset] body .card,
html[data-theme-preset] body .card-body {
    background-color: var(--surface);
    border-color: var(--border);
    color: var(--on-surface);
}
html[data-theme-preset] body .nav-tabs-dark .nav-link {
    color: var(--on-surface-muted);
}
html[data-theme-preset] body .nav-tabs-dark .nav-link:hover {
    color: var(--accent-text);
}
html[data-theme-preset] body .nav-tabs-dark .nav-link.active {
    color: var(--accent-text);
    border-color: var(--primary);
}
html[data-theme-preset] body .dash-spreadsheet-container .dash-spreadsheet-inner th {
    background-color: var(--surface-2) !important;
    color: var(--on-surface) !important;
    border-color: var(--border) !important;
}
html[data-theme-preset] body .preset-select {
    min-width: 15rem;
    background-color: var(--surface);
    color: var(--on-surface);
    border: 1px solid var(--border-strong);
}
html[data-theme-preset] body .preset-pending-badge {
    border: 1px solid var(--header-text);
    color: var(--header-text);
}
"""


def render_preset_css() -> str:
    """Render ``assets/theme_presets.css`` from the tokens in this module."""
    parts = [
        "/*\n"
        " * GENERATED by py_visualize/dash/theme_presets.py. Do not edit by hand.\n"
        " * Regenerate with: python -m py_visualize.dash.theme_presets\n"
        " *\n"
        " * Inert unless <html data-theme-preset> is set, which only happens with\n"
        ' * create_dashboard(theme_system="presets"). `bp` is a neutral placeholder\n'
        " * pending confirmation, not a brand palette.\n"
        " */\n"
    ]
    for pid, preset in DASHBOARD_PRESETS.items():
        lines = [f"html[data-theme-preset='{pid}'] body {{", f"    color-scheme: {preset['mode']};"]
        for key, value in preset["tokens"].items():
            lines.append(f"    --{_kebab(key)}: {value};")
        for legacy_var, key in _LEGACY_VAR_MAP:
            lines.append(f"    {legacy_var}: var(--{_kebab(key)});")
        lines.append("}")
        parts.append("\n".join(lines) + "\n")
    parts.append(_STATIC_RULES.lstrip("\n"))
    return "\n".join(parts)


def parse_presets_ts(source: str) -> Dict[str, Dict[str, Any]]:
    """Parse ``presets.ts`` into ``{id: {mode, pending_confirmation, tokens}}``.

    Used by the parity test; kept here so the CLI can also check drift.
    """

    def snake(name: str) -> str:
        return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()

    blocks = {
        m.group(1): m.group(2)
        for m in re.finditer(r"const (\w+)_TOKENS: ThemeTokens = \{(.*?)\n\};", source, re.S)
    }
    token_sets: Dict[str, Dict[str, str]] = {}
    for const_name, body in blocks.items():
        tokens = {snake(k): v for k, v in re.findall(r"(\w+):\s*'([^']*)'", body)}
        token_sets[const_name.lower()] = tokens

    presets: Dict[str, Dict[str, Any]] = {}
    for m in re.finditer(
        r"id:\s*'(\w+)',\s*label:\s*'([^']*)',\s*mode:\s*'(\w+)',\s*"
        r"pendingConfirmation:\s*(true|false),\s*tokens:\s*(\w+)_TOKENS",
        source,
    ):
        pid, label, mode, pending, const_name = m.groups()
        presets[pid] = {
            "label": label,
            "mode": mode,
            "pending_confirmation": pending == "true",
            "tokens": token_sets[const_name.lower()],
        }
    return presets


if __name__ == "__main__":
    PRESET_CSS_PATH.write_text(render_preset_css(), encoding="utf-8")
    print(f"wrote {PRESET_CSS_PATH}")
