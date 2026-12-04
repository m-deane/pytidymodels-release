"""Callback modules for the dashboard."""

from py_visualize.dash.callbacks.model_details_cb import register_model_details_callbacks
from py_visualize.dash.callbacks.model_comparison_cb import register_model_comparison_callbacks

__all__ = ["register_model_details_callbacks", "register_model_comparison_callbacks"]
