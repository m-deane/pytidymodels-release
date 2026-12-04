"""Explanation module for understanding divergence drivers using SHAP."""

from py_signals.explanation.shap_explainer import (
    DivergenceExplainer,
    ExplanationResult,
    FeatureContribution,
    explain_divergence,
)

__all__ = [
    "DivergenceExplainer",
    "ExplanationResult",
    "FeatureContribution",
    "explain_divergence",
]
