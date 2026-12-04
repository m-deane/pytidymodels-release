"""Analysis modules for py-story."""

from py_story.analysis.importance import analyze_importance, ImportanceAnalyzer
from py_story.analysis.relationships import analyze_relationships, RelationshipAnalyzer
from py_story.analysis.causal_attribution import (
    extract_causal_graph,
    classify_relationship,
    CausalAnalyzer,
)
from py_story.analysis.counterfactuals import generate_counterfactuals
from py_story.analysis.time_varying import analyze_time_varying_importance
from py_story.analysis.ale_curves import compute_ale, compute_ale_all_features, plot_ale_curve
from py_story.analysis.diagnostics import DiagnosticAnalyzer, run_quick_diagnostics

__all__ = [
    "analyze_importance",
    "ImportanceAnalyzer",
    "analyze_relationships",
    "RelationshipAnalyzer",
    "extract_causal_graph",
    "classify_relationship",
    "CausalAnalyzer",
    "generate_counterfactuals",
    "analyze_time_varying_importance",
    "compute_ale",
    "compute_ale_all_features",
    "plot_ale_curve",
    # Diagnostics (NEW)
    "DiagnosticAnalyzer",
    "run_quick_diagnostics",
]
