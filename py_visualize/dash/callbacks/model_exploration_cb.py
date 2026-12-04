"""
Backward-compatible shim: model_exploration_cb was renamed to model_comparison_cb.
"""

from py_visualize.dash.callbacks.model_comparison_cb import (
    register_model_comparison_callbacks as register_model_exploration_callbacks,
)

__all__ = ["register_model_exploration_callbacks"]
