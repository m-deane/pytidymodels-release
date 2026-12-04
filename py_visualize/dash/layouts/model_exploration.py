"""
Backward-compatible shim: model_exploration was renamed to model_comparison.
"""

from py_visualize.dash.layouts.model_comparison import (
    create_model_comparison_layout as create_model_exploration_layout,
)

__all__ = ["create_model_exploration_layout"]
