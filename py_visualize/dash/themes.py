"""
Theme configuration module for py-tidymodels dashboards.

Provides centralized theme management with support for multiple color schemes,
including helper functions for consistent styling across DataTables, Cards,
and Plotly charts.

This module defines two built-in themes:
- emerald_dark: Modern dark theme with emerald accent colors
- light: Clean light theme with green accent colors

Each theme includes a complete color palette, bootstrap theme mapping,
and plotly template configuration.
"""

from typing import Dict, List, Any
import dash_bootstrap_components as dbc

# =============================================================================
# Theme Definitions
# =============================================================================

DASHBOARD_THEMES: Dict[str, Dict[str, Any]] = {
    "emerald_dark": {
        "name": "Emerald Dark",
        "description": "Modern dark theme with emerald accent colors for professional dashboards",
        "colors": {
            # Backgrounds
            "bg_primary": "#0f172a",  # slate-900 - main background
            "bg_secondary": "#1e293b",  # slate-800 - chart background
            "bg_tertiary": "rgba(30, 41, 59, 0.5)",  # slate-800/50 - cards
            # Text Colors
            "text_primary": "#e2e8f0",  # slate-200
            "text_secondary": "#94a3b8",  # slate-400
            "text_dim": "#64748b",  # slate-500
            # Accent Colors
            "accent": "#10b981",  # emerald-500
            "accent_light": "#34d399",  # emerald-400
            "accent_dark": "#059669",  # emerald-600
            # Supporting Colors
            "warning": "#f59e0b",  # amber-500
            "error": "#ef4444",  # red-500
            "info": "#3b82f6",  # blue-500
            "success": "#10b981",  # emerald-500
            # UI Elements
            "border": "rgba(51, 65, 85, 0.5)",  # slate-700/50
            "grid": "#334155",  # slate-700
            "card_bg": "rgba(30, 41, 59, 0.5)",  # same as bg_tertiary
            "hover": "rgba(51, 65, 85, 0.2)",  # slate-700/20
            # Header Colors
            "header_gradient_start": "#059669",  # emerald-600
            "header_gradient_end": "#047857",  # emerald-700
        },
        "bootstrap_theme": dbc.themes.DARKLY,
        "plotly_template": "plotly_dark",
    },
    "light": {
        "name": "Light",
        "description": "Clean light theme with green accent colors for traditional dashboards",
        "colors": {
            # Backgrounds
            "bg_primary": "#ffffff",  # white - main background
            "bg_secondary": "#f8f9fa",  # light gray - chart background
            "bg_tertiary": "#ffffff",  # white - cards
            # Text Colors
            "text_primary": "#212529",  # dark gray
            "text_secondary": "#6c757d",  # gray
            "text_dim": "#adb5bd",  # light gray
            # Accent Colors
            "accent": "#2e7d32",  # green-700
            "accent_light": "#4caf50",  # green-500
            "accent_dark": "#1b5e20",  # green-900
            # Supporting Colors
            "warning": "#ffc107",  # amber
            "error": "#dc3545",  # red
            "info": "#0d6efd",  # blue
            "success": "#28a745",  # green
            # UI Elements
            "border": "#dee2e6",  # light border
            "grid": "#e9ecef",  # light grid
            "card_bg": "#ffffff",  # white cards
            "hover": "rgba(0, 0, 0, 0.05)",  # light hover
            # Header Colors
            "header_gradient_start": "#2e7d32",  # green-700
            "header_gradient_end": "#1b5e20",  # green-900
        },
        "bootstrap_theme": dbc.themes.BOOTSTRAP,
        "plotly_template": "plotly_white",
    },
}


# =============================================================================
# Core Helper Functions
# =============================================================================


def get_default_theme() -> str:
    """
    Get the default theme name.

    Returns
    -------
    str
        Default theme name ('emerald_dark')

    Examples
    --------
    >>> get_default_theme()
    'emerald_dark'
    """
    return "emerald_dark"


def get_colors(theme_name: str = "emerald_dark") -> Dict[str, str]:
    """
    Get the color dictionary for a specific theme.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme ('emerald_dark' or 'light')

    Returns
    -------
    dict
        Dictionary of color values

    Raises
    ------
    ValueError
        If theme_name is not recognized

    Examples
    --------
    >>> colors = get_colors('emerald_dark')
    >>> colors['accent']
    '#10b981'

    >>> colors = get_colors('light')
    >>> colors['bg_primary']
    '#ffffff'
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    return DASHBOARD_THEMES[theme_name]["colors"].copy()


def get_plotly_theme(theme_name: str = "emerald_dark") -> str:
    """
    Get the Plotly template name for a specific theme.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme

    Returns
    -------
    str
        Plotly template name ('plotly_dark' or 'plotly_white')

    Raises
    ------
    ValueError
        If theme_name is not recognized

    Examples
    --------
    >>> get_plotly_theme('emerald_dark')
    'plotly_dark'

    >>> get_plotly_theme('light')
    'plotly_white'
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    return DASHBOARD_THEMES[theme_name]["plotly_template"]


def get_card_props(theme_name: str = "emerald_dark") -> Dict[str, Any]:
    """
    Get Card component properties for a specific theme.

    Returns a dictionary with className and style properties suitable
    for use with dash_bootstrap_components.Card.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme

    Returns
    -------
    dict
        Dictionary with 'className' and 'style' keys

    Raises
    ------
    ValueError
        If theme_name is not recognized

    Examples
    --------
    >>> card_props = get_card_props('emerald_dark')
    >>> card = dbc.Card([...], **card_props)

    >>> card_props = get_card_props('light')
    >>> card_props['style']['backgroundColor']
    '#ffffff'
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    colors = DASHBOARD_THEMES[theme_name]["colors"]

    return {
        "className": "card",
        "style": {
            "backgroundColor": colors["card_bg"],
            "border": f"1px solid {colors['border']}",
            "borderRadius": "8px",
            "boxShadow": (
                "0 2px 8px rgba(0, 0, 0, 0.1)"
                if theme_name == "light"
                else "0 2px 8px rgba(0, 0, 0, 0.3)"
            ),
        },
    }


def get_datatable_styles(theme_name: str = "emerald_dark") -> Dict[str, Any]:
    """
    Get complete styling dictionary for dash_table.DataTable components.

    Returns a dictionary with style_cell, style_header, and style_data_conditional
    properties suitable for direct use with DataTable components.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme

    Returns
    -------
    dict
        Dictionary with keys:
        - 'style_cell': Cell styling
        - 'style_header': Header styling
        - 'style_data_conditional': Conditional formatting rules (empty list)
        - 'style_table': Table container styling

    Raises
    ------
    ValueError
        If theme_name is not recognized

    Examples
    --------
    >>> from dash import dash_table
    >>> styles = get_datatable_styles('emerald_dark')
    >>> table = dash_table.DataTable(
    ...     data=df.to_dict('records'),
    ...     columns=[{'name': c, 'id': c} for c in df.columns],
    ...     **styles
    ... )

    >>> # For light theme
    >>> styles = get_datatable_styles('light')
    >>> table = dash_table.DataTable(data=data, columns=cols, **styles)
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    colors = DASHBOARD_THEMES[theme_name]["colors"]

    # Base styles that apply to all themes
    base_style_cell = {
        "textAlign": "left",
        "padding": "5px",
        "fontSize": "12px",
        "border": f"1px solid {colors['border']}",
    }

    base_style_header = {
        "fontWeight": "bold",
        "textAlign": "left",
    }

    base_style_table = {
        "overflowX": "auto",
    }

    # Theme-specific styles
    if theme_name == "emerald_dark":
        style_cell = {
            **base_style_cell,
            "backgroundColor": colors["bg_secondary"],
            "color": colors["text_primary"],
        }

        style_header = {
            **base_style_header,
            "backgroundColor": colors["header_gradient_start"],
            "color": "white",
        }

    else:  # light theme
        style_cell = {
            **base_style_cell,
            "backgroundColor": colors["bg_primary"],
            "color": colors["text_primary"],
        }

        style_header = {
            **base_style_header,
            "backgroundColor": colors["header_gradient_start"],
            "color": "white",
        }

    return {
        "style_cell": style_cell,
        "style_header": style_header,
        "style_data_conditional": [],  # Can be extended by caller
        "style_table": base_style_table,
    }


def get_bootstrap_theme(theme_name: str = "emerald_dark"):
    """
    Get the dash_bootstrap_components theme constant for a specific theme.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme

    Returns
    -------
    str
        Bootstrap theme URL from dbc.themes

    Raises
    ------
    ValueError
        If theme_name is not recognized

    Examples
    --------
    >>> from dash import Dash
    >>> import dash_bootstrap_components as dbc
    >>> theme = get_bootstrap_theme('emerald_dark')
    >>> app = Dash(__name__, external_stylesheets=[theme])

    >>> theme = get_bootstrap_theme('light')
    >>> app = Dash(__name__, external_stylesheets=[theme])
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    return DASHBOARD_THEMES[theme_name]["bootstrap_theme"]


def get_theme_info(theme_name: str = "emerald_dark") -> Dict[str, str]:
    """
    Get theme metadata (name and description).

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme

    Returns
    -------
    dict
        Dictionary with 'name' and 'description' keys

    Raises
    ------
    ValueError
        If theme_name is not recognized

    Examples
    --------
    >>> info = get_theme_info('emerald_dark')
    >>> info['name']
    'Emerald Dark'
    >>> info['description']
    'Modern dark theme with emerald accent colors for professional dashboards'
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    theme = DASHBOARD_THEMES[theme_name]
    return {
        "name": theme["name"],
        "description": theme["description"],
    }


def list_available_themes() -> List[str]:
    """
    Get list of all available theme names.

    Returns
    -------
    list of str
        List of theme names

    Examples
    --------
    >>> list_available_themes()
    ['emerald_dark', 'light']
    """
    return list(DASHBOARD_THEMES.keys())


# =============================================================================
# Advanced Styling Helpers
# =============================================================================


def get_header_gradient_style(theme_name: str = "emerald_dark") -> Dict[str, str]:
    """
    Get CSS style dictionary for header gradient backgrounds.

    Useful for Card headers and other prominent UI elements.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme

    Returns
    -------
    dict
        Dictionary with gradient background style

    Raises
    ------
    ValueError
        If theme_name is not recognized

    Examples
    --------
    >>> header_style = get_header_gradient_style('emerald_dark')
    >>> card_header = dbc.CardHeader("Title", style=header_style)
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    colors = DASHBOARD_THEMES[theme_name]["colors"]

    return {
        "background": f"linear-gradient(to right, {colors['header_gradient_start']}, {colors['header_gradient_end']})",
        "color": "white",
        "fontWeight": "600",
        "padding": "8px 15px",
        "fontSize": "0.9rem",
        "borderRadius": "7px 7px 0 0",
    }


def get_button_style(theme_name: str = "emerald_dark", variant: str = "primary") -> Dict[str, str]:
    """
    Get CSS style dictionary for button components.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme
    variant : str, default='primary'
        Button variant: 'primary', 'secondary', 'success', 'warning', 'error'

    Returns
    -------
    dict
        Dictionary with button style properties

    Raises
    ------
    ValueError
        If theme_name is not recognized or variant is invalid

    Examples
    --------
    >>> btn_style = get_button_style('emerald_dark', 'primary')
    >>> button = html.Button("Click", style=btn_style)

    >>> btn_style = get_button_style('light', 'warning')
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    valid_variants = ["primary", "secondary", "success", "warning", "error"]
    if variant not in valid_variants:
        raise ValueError(f"Invalid variant '{variant}'. " f"Must be one of: {valid_variants}")

    colors = DASHBOARD_THEMES[theme_name]["colors"]

    # Map variants to colors
    variant_colors = {
        "primary": colors["accent"],
        "secondary": colors["bg_secondary"],
        "success": colors["success"],
        "warning": colors["warning"],
        "error": colors["error"],
    }

    bg_color = variant_colors[variant]
    text_color = "white" if variant != "secondary" else colors["text_primary"]

    return {
        "backgroundColor": bg_color,
        "color": text_color,
        "border": f"1px solid {bg_color}",
        "borderRadius": "4px",
        "padding": "8px 16px",
        "fontSize": "0.875rem",
        "fontWeight": "500",
        "cursor": "pointer",
    }


def get_alert_style(theme_name: str = "emerald_dark", alert_type: str = "info") -> Dict[str, str]:
    """
    Get CSS style dictionary for alert/notification components.

    Parameters
    ----------
    theme_name : str, default='emerald_dark'
        Name of the theme
    alert_type : str, default='info'
        Alert type: 'info', 'success', 'warning', 'error'

    Returns
    -------
    dict
        Dictionary with alert style properties

    Raises
    ------
    ValueError
        If theme_name is not recognized or alert_type is invalid

    Examples
    --------
    >>> alert_style = get_alert_style('emerald_dark', 'warning')
    >>> alert = dbc.Alert("Warning message", style=alert_style)
    """
    if theme_name not in DASHBOARD_THEMES:
        raise ValueError(
            f"Unknown theme '{theme_name}'. " f"Available themes: {list(DASHBOARD_THEMES.keys())}"
        )

    valid_types = ["info", "success", "warning", "error"]
    if alert_type not in valid_types:
        raise ValueError(f"Invalid alert_type '{alert_type}'. " f"Must be one of: {valid_types}")

    colors = DASHBOARD_THEMES[theme_name]["colors"]

    # Map alert types to colors
    type_colors = {
        "info": colors["info"],
        "success": colors["success"],
        "warning": colors["warning"],
        "error": colors["error"],
    }

    accent_color = type_colors[alert_type]

    return {
        "backgroundColor": f"rgba({_hex_to_rgb(accent_color)}, 0.2)",
        "border": f"1px solid {accent_color}",
        "borderRadius": "4px",
        "color": accent_color if theme_name == "emerald_dark" else colors["text_primary"],
        "padding": "12px 16px",
        "fontSize": "0.875rem",
    }


# =============================================================================
# Backwards Compatibility Aliases
# =============================================================================


def get_card_style(theme: str = "emerald_dark") -> Dict[str, str]:
    """
    Get Card styling for theme (backwards compatibility alias).

    Parameters
    ----------
    theme : str, default='emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    dict
        CSS style dictionary for Card components

    Examples
    --------
    >>> style = get_card_style('emerald_dark')
    >>> card = dbc.Card(children=[...], style=style)
    """
    colors = get_colors(theme)

    return {
        "backgroundColor": colors["card_bg"],
        "borderColor": colors["border"],
        "color": colors["text_primary"],
    }


def get_table_className(theme: str = "emerald_dark") -> str:
    """
    Get Bootstrap table className for theme.

    Parameters
    ----------
    theme : str, default='emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    str
        Bootstrap table className

    Examples
    --------
    >>> className = get_table_className('emerald_dark')
    >>> table = dbc.Table(children=[...], className=className)
    """
    if theme == "emerald_dark":
        return "table-dark table-striped table-hover"
    else:
        return "table table-striped table-hover"


def apply_theme_to_datatable_styles(
    style_cell: Dict[str, Any],
    style_header: Dict[str, Any],
    style_data: Dict[str, Any],
    theme: str = "emerald_dark",
) -> tuple:
    """
    Apply theme colors to existing DataTable style dictionaries.

    Useful when you need to merge custom styles with theme colors.

    Parameters
    ----------
    style_cell : dict
        Custom cell styles
    style_header : dict
        Custom header styles
    style_data : dict
        Custom data styles
    theme : str, default='emerald_dark'
        Theme name ('emerald_dark' or 'light')

    Returns
    -------
    tuple
        (style_cell, style_header, style_data) with theme applied

    Examples
    --------
    >>> custom_cell = {'padding': '10px', 'fontSize': '14px'}
    >>> custom_header = {'fontWeight': 'bold'}
    >>> custom_data = {}
    >>> cell, header, data = apply_theme_to_datatable_styles(
    ...     custom_cell, custom_header, custom_data, 'emerald_dark'
    ... )
    """
    theme_styles = get_datatable_styles(theme)

    # Merge custom styles with theme (custom takes precedence)
    merged_cell = {**theme_styles["style_cell"], **style_cell}
    merged_header = {**theme_styles["style_header"], **style_header}
    merged_data = {**style_data}  # No default style_data, so just use custom

    return merged_cell, merged_header, merged_data


# =============================================================================
# Internal Utilities
# =============================================================================


def _hex_to_rgb(hex_color: str) -> str:
    """
    Convert hex color to RGB string (internal helper).

    Parameters
    ----------
    hex_color : str
        Hex color string (e.g., '#10b981')

    Returns
    -------
    str
        RGB values as comma-separated string (e.g., '16, 185, 129')
    """
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    return f"{r}, {g}, {b}"


# =============================================================================
# Legacy Aliases for Backward Compatibility
# =============================================================================

# Alias for backward compatibility with existing code
THEME_COLORS = {
    theme_name: theme_config["colors"] for theme_name, theme_config in DASHBOARD_THEMES.items()
}
