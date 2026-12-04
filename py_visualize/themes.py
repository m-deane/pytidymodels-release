"""
Visualization themes for py-tidymodels Plotly charts.

Provides pre-configured themes for different use cases:
- Corporate: Professional appearance for business reports
- Academic: Clean, publication-ready styling
- Minimal: Simple, distraction-free design
- Dark: Dark mode for presentations
- Emerald Dark: Dashboard-optimized dark theme

This is the canonical location for Plotly figure theming.
Other packages (e.g., py_story) should import from here.

Usage:
    from py_visualize.themes import apply_theme

    fig = go.Figure(...)
    fig = apply_theme(fig, 'corporate')
    fig.show()
"""

from typing import Optional, Dict, Any
import copy
import warnings
import plotly.graph_objects as go

# Theme definitions
THEMES = {
    "corporate": {
        "name": "Corporate",
        "description": "Professional business reports",
        "colors": {
            "primary": "#1f77b4",  # Blue
            "secondary": "#ff7f0e",  # Orange
            "critical": "#d62728",  # Red
            "moderate": "#ff9933",  # Light orange
            "minor": "#95a5a6",  # Gray
            "success": "#2ecc71",  # Green
            "warning": "#f39c12",  # Yellow
            "background": "#ffffff",
            "paper": "#f8f9fa",
            "text": "#2c3e50",
            "grid": "rgba(0,0,0,0.1)",
        },
        "fonts": {
            "family": "Arial, sans-serif",
            "title_size": 18,
            "axis_title_size": 14,
            "axis_label_size": 12,
            "legend_size": 11,
        },
        "layout": {
            "showlegend": True,
            "hovermode": "closest",
            "margin": {"l": 60, "r": 30, "t": 80, "b": 60},
        },
    },
    "academic": {
        "name": "Academic",
        "description": "Publication-ready styling",
        "colors": {
            "primary": "#2c3e50",  # Dark blue-gray
            "secondary": "#e74c3c",  # Red
            "critical": "#c0392b",  # Dark red
            "moderate": "#f39c12",  # Orange
            "minor": "#7f8c8d",  # Medium gray
            "success": "#27ae60",  # Dark green
            "warning": "#d68910",  # Dark yellow
            "background": "#ffffff",
            "paper": "#ffffff",
            "text": "#000000",
            "grid": "rgba(0,0,0,0.2)",
        },
        "fonts": {
            "family": "Times New Roman, serif",
            "title_size": 16,
            "axis_title_size": 14,
            "axis_label_size": 12,
            "legend_size": 11,
        },
        "layout": {
            "showlegend": True,
            "hovermode": "closest",
            "margin": {"l": 70, "r": 40, "t": 60, "b": 70},
        },
    },
    "minimal": {
        "name": "Minimal",
        "description": "Clean, distraction-free design",
        "colors": {
            "primary": "#333333",  # Dark gray
            "secondary": "#666666",  # Medium gray
            "critical": "#000000",  # Black
            "moderate": "#555555",  # Gray
            "minor": "#999999",  # Light gray
            "success": "#2ecc71",  # Green (for contrast)
            "warning": "#f39c12",  # Orange (for contrast)
            "background": "#ffffff",
            "paper": "#ffffff",
            "text": "#333333",
            "grid": "rgba(0,0,0,0.05)",
        },
        "fonts": {
            "family": "Helvetica, Arial, sans-serif",
            "title_size": 16,
            "axis_title_size": 13,
            "axis_label_size": 11,
            "legend_size": 10,
        },
        "layout": {
            "showlegend": True,
            "hovermode": "closest",
            "margin": {"l": 50, "r": 20, "t": 50, "b": 50},
        },
    },
    "dark": {
        "name": "Dark Mode",
        "description": "Dark background for presentations",
        "colors": {
            "primary": "#3498db",  # Bright blue
            "secondary": "#e67e22",  # Bright orange
            "critical": "#e74c3c",  # Bright red
            "moderate": "#f39c12",  # Bright yellow
            "minor": "#95a5a6",  # Gray
            "success": "#2ecc71",  # Bright green
            "warning": "#f39c12",  # Bright yellow
            "background": "#2c3e50",
            "paper": "#34495e",
            "text": "#ecf0f1",
            "grid": "rgba(255,255,255,0.1)",
        },
        "fonts": {
            "family": "Arial, sans-serif",
            "title_size": 18,
            "axis_title_size": 14,
            "axis_label_size": 12,
            "legend_size": 11,
        },
        "layout": {
            "showlegend": True,
            "hovermode": "closest",
            "margin": {"l": 60, "r": 30, "t": 80, "b": 60},
        },
    },
    "emerald_dark": {
        "name": "Emerald Dark",
        "description": "Dark emerald theme for dashboards",
        "colors": {
            "primary": "#10b981",  # Emerald-500
            "secondary": "#f59e0b",  # Amber-500
            "critical": "#ef4444",  # Red-500
            "moderate": "#f59e0b",  # Amber-500
            "minor": "#64748b",  # Slate-500
            "success": "#10b981",  # Emerald-500
            "warning": "#f59e0b",  # Amber-500
            "background": "#1e293b",  # Chart background (slate-800)
            "paper": "#0f172a",  # Main background (slate-900)
            "text": "#e2e8f0",  # Slate-200
            "text_muted": "#94a3b8",  # Slate-400
            "text_dim": "#64748b",  # Slate-500
            "grid": "#334155",  # Slate-700
            "accent": "#10b981",  # Emerald-500
            "accent_text": "#34d399",  # Emerald-400
            "accent_bg": "rgba(16, 185, 129, 0.2)",  # Emerald-600/20
            "border": "rgba(51, 65, 85, 0.5)",  # Slate-700/50
            "card_bg": "rgba(30, 41, 59, 0.5)",  # Slate-800/50
            "hover_bg": "rgba(51, 65, 85, 0.2)",  # Slate-700/20
        },
        "fonts": {
            "family": "Inter, -apple-system, system-ui, sans-serif",
            "title_size": 18,
            "axis_title_size": 14,
            "axis_label_size": 12,
            "legend_size": 11,
        },
        "layout": {
            "showlegend": True,
            "hovermode": "x unified",
            "margin": {"l": 60, "r": 30, "t": 80, "b": 60},
        },
    },
    # Dashboard presets. `dark` is the pre-existing presentation theme above.
    # `light` matches the React light preset. `bp` is a neutral placeholder
    # derived from that light preset; the palette is pending confirmation.
    "light": {
        "name": "Light",
        "description": "Dashboard light preset (slate paper, emerald accent)",
        "colors": {
            "primary": "#059669",
            "secondary": "#047857",
            "critical": "#dc2626",
            "moderate": "#b45309",
            "minor": "#94a3b8",
            "success": "#16a34a",
            "warning": "#b45309",
            "background": "#ffffff",
            "paper": "#f8fafc",
            "text": "#1e293b",
            "grid": "#e2e8f0",
            "accent": "#059669",
        },
        "fonts": {
            "family": "Inter, -apple-system, system-ui, sans-serif",
            "title_size": 18,
            "axis_title_size": 14,
            "axis_label_size": 12,
            "legend_size": 11,
        },
        "layout": {
            "showlegend": True,
            "hovermode": "closest",
            "margin": {"l": 60, "r": 30, "t": 80, "b": 60},
        },
    },
    "bp": {
        "name": "BP (pending confirmation)",
        "description": (
            "Neutral placeholder pending confirmation. "
            "Derived from the light preset. Not a brand palette."
        ),
        "colors": {
            "primary": "#3f3f46",
            "secondary": "#52525b",
            "critical": "#dc2626",
            "moderate": "#a1a1aa",
            "minor": "#a1a1aa",
            "success": "#3f3f46",
            "warning": "#52525b",
            "background": "#ffffff",
            "paper": "#f4f4f5",
            "text": "#18181b",
            "grid": "#d4d4d8",
            "accent": "#3f3f46",
        },
        "fonts": {
            "family": "Inter, -apple-system, system-ui, sans-serif",
            "title_size": 18,
            "axis_title_size": 14,
            "axis_label_size": 12,
            "legend_size": 11,
        },
        "layout": {
            "showlegend": True,
            "hovermode": "closest",
            "margin": {"l": 60, "r": 30, "t": 80, "b": 60},
        },
    },
}


# Names shared with react-dashboard/frontend/src/theme/presets.ts.
# `dark` is the existing presentation theme in THEMES; `light` and `bp` are
# the dashboard presets added alongside it.
DASHBOARD_PRESET_NAMES = ("dark", "light", "bp")


def apply_theme(
    fig: "go.Figure", theme: str = "emerald_dark", custom_colors: Optional[Dict[str, str]] = None
) -> "go.Figure":
    """
    Apply theme to Plotly figure.

    Parameters
    ----------
    fig : plotly.graph_objects.Figure
        Figure to apply theme to
    theme : str
        Theme name ('emerald_dark', 'corporate', 'academic', 'minimal', 'dark')
        Default: 'emerald_dark'
    custom_colors : dict, optional
        Custom color overrides (e.g., {'primary': '#ff0000'})

    Returns
    -------
    plotly.graph_objects.Figure
        Figure with theme applied

    Examples
    --------
    >>> from py_visualize.themes import apply_theme
    >>> fig = go.Figure(...)
    >>> fig = apply_theme(fig, 'corporate')
    >>> fig.show()

    >>> # Custom colors
    >>> fig = apply_theme(fig, 'corporate', custom_colors={'critical': '#ff0000'})
    """
    try:
        pass
    except ImportError:
        warnings.warn("Plotly not installed. Cannot apply theme.")
        return fig

    if theme not in THEMES:
        warnings.warn(
            f"Unknown theme '{theme}'. Available: {list(THEMES.keys())}. Using 'emerald_dark'."
        )
        theme = "emerald_dark"

    # Deep copy: a shallow copy() leaves nested dicts (e.g. 'colors') as
    # references into the shared THEMES registry, so custom_colors.update()
    # below would otherwise permanently mutate THEMES[theme] for every
    # future caller.
    theme_config = copy.deepcopy(THEMES[theme])

    # Apply custom color overrides
    if custom_colors:
        theme_config["colors"].update(custom_colors)

    colors = theme_config["colors"]
    fonts = theme_config["fonts"]
    layout = theme_config["layout"]

    # Update layout
    fig.update_layout(
        # Background colors
        plot_bgcolor=colors["background"],
        paper_bgcolor=colors["paper"],
        # Fonts
        font=dict(family=fonts["family"], size=fonts["axis_label_size"], color=colors["text"]),
        title_font=dict(family=fonts["family"], size=fonts["title_size"], color=colors["text"]),
        # Legend - improved readability
        showlegend=layout["showlegend"],
        legend=dict(
            font=dict(size=fonts["legend_size"], color=colors["text"]),
            bgcolor=(
                "rgba(15, 23, 42, 0.95)"
                if theme == "emerald_dark"
                else ("rgba(255,255,255,0.9)" if theme not in ["dark"] else "rgba(44, 62, 80, 0.9)")
            ),
            bordercolor=colors["grid"],
            borderwidth=1,
        ),
        # Hover mode
        hovermode=layout["hovermode"],
        # Margins
        margin=layout["margin"],
        # Hover label styling - improved readability
        hoverlabel=dict(
            bgcolor=(
                "rgba(15, 23, 42, 0.95)"
                if theme == "emerald_dark"
                else (
                    "rgba(255,255,255,0.95)" if theme not in ["dark"] else "rgba(44, 62, 80, 0.95)"
                )
            ),
            font_size=12,
            font_family=fonts["family"],
            font_color=colors["text"],
            bordercolor=colors.get("accent", colors["primary"]),
        ),
    )

    # Update axes
    fig.update_xaxes(
        title_font=dict(size=fonts["axis_title_size"]),
        tickfont=dict(size=fonts["axis_label_size"]),
        gridcolor=colors["grid"],
        zerolinecolor=colors["grid"],
    )

    fig.update_yaxes(
        title_font=dict(size=fonts["axis_title_size"]),
        tickfont=dict(size=fonts["axis_label_size"]),
        gridcolor=colors["grid"],
        zerolinecolor=colors["grid"],
    )

    # Update trace colors if they use default colors
    for trace in fig.data:
        if hasattr(trace, "marker") and trace.marker.color is not None:
            if isinstance(trace.marker.color, str):
                pass
            elif hasattr(trace.marker.color, "__iter__"):
                pass

    return fig


def get_theme_colors(theme: str = "emerald_dark") -> Dict[str, str]:
    """
    Get color palette for a theme.

    Parameters
    ----------
    theme : str
        Theme name

    Returns
    -------
    dict
        Color palette mapping

    Examples
    --------
    >>> colors = get_theme_colors('corporate')
    >>> print(colors['critical'])  # '#d62728'
    """
    if theme not in THEMES:
        warnings.warn(f"Unknown theme '{theme}'. Using 'emerald_dark'.")
        theme = "emerald_dark"

    return THEMES[theme]["colors"].copy()


def list_themes() -> Dict[str, str]:
    """
    List available themes.

    Returns
    -------
    dict
        Mapping of theme name to description

    Examples
    --------
    >>> themes = list_themes()
    >>> for name, desc in themes.items():
    ...     print(f"{name}: {desc}")
    """
    return {name: config["description"] for name, config in THEMES.items()}


def create_custom_theme(
    name: str,
    colors: Dict[str, str],
    fonts: Optional[Dict[str, Any]] = None,
    layout: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Create custom theme.

    Parameters
    ----------
    name : str
        Theme name
    colors : dict
        Color mapping (must include: primary, secondary, critical, moderate,
        minor, background, paper, text, grid)
    fonts : dict, optional
        Font configuration
    layout : dict, optional
        Layout configuration

    Examples
    --------
    >>> create_custom_theme(
    ...     'brand',
    ...     colors={
    ...         'primary': '#ff0000',
    ...         'secondary': '#0000ff',
    ...         'critical': '#ff0000',
    ...         'moderate': '#ffaa00',
    ...         'minor': '#cccccc',
    ...         'success': '#00ff00',
    ...         'warning': '#ffaa00',
    ...         'background': '#ffffff',
    ...         'paper': '#fafafa',
    ...         'text': '#000000',
    ...         'grid': 'rgba(0,0,0,0.1)'
    ...     }
    ... )
    >>> fig = apply_theme(fig, 'brand')
    """
    # Validate required colors
    required_colors = [
        "primary",
        "secondary",
        "critical",
        "moderate",
        "minor",
        "background",
        "paper",
        "text",
        "grid",
    ]
    missing = set(required_colors) - set(colors.keys())
    if missing:
        raise ValueError(f"Missing required colors: {missing}")

    # Use default fonts/layout if not provided
    default_fonts = THEMES["corporate"]["fonts"].copy()
    default_layout = THEMES["corporate"]["layout"].copy()

    if fonts:
        default_fonts.update(fonts)
    if layout:
        default_layout.update(layout)

    # Add to THEMES
    THEMES[name] = {
        "name": name,
        "description": "Custom theme",
        "colors": colors,
        "fonts": default_fonts,
        "layout": default_layout,
    }
