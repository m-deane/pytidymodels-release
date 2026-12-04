"""
Visualization themes for py-story charts.

This module re-exports theming functions from the canonical location
in py_visualize.themes. All theme definitions and functions are
maintained there to avoid upward dependency violations.

Usage:
    from py_story.visualizations import apply_theme

    fig = story.plot_importance()
    fig = apply_theme(fig, 'corporate')
    fig.show()
"""

from py_visualize.themes import (
    THEMES,
    apply_theme,
    get_theme_colors,
    list_themes,
    create_custom_theme,
)

__all__ = [
    "THEMES",
    "apply_theme",
    "get_theme_colors",
    "list_themes",
    "create_custom_theme",
]
