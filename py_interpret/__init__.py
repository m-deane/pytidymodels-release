"""
py_interpret: Model interpretability using SHAP

Provides comprehensive model interpretability framework using SHAP
(SHapley Additive exPlanations) for variable-level contribution analysis.

Main components:
- ShapEngine: Core SHAP computation engine
- Visualization functions: summary_plot, waterfall_plot, force_plot, dependence_plot, temporal_plot
- Integration with ModelFit, WorkflowFit, and NestedWorkflowFit via explain() and explain_plot() methods
"""

from py_interpret.shap_engine import ShapEngine
from py_interpret.hybrid_shap import explain_hybrid, is_hybrid_fit
from py_interpret.visualizations import (
    summary_plot,
    waterfall_plot,
    force_plot,
    dependence_plot,
    temporal_plot,
)
from py_interpret.partial_effects import partial_effects, _check_ale_bin_sizes
from py_interpret.fact_sheet import shap_fact_sheet

__version__ = "1.1.0"

from py_interpret.rules import (
    extract_rules,
    active_predictors,
    num_trees,
    rect_split_to_expr,
    combine_rule_elements,
    rule_expression,
    num_ensemble_members,
)

__all__ = [
    "ShapEngine",
    "explain_hybrid",
    "is_hybrid_fit",
    "summary_plot",
    "waterfall_plot",
    "force_plot",
    "dependence_plot",
    "temporal_plot",
    "partial_effects",
    "shap_fact_sheet",
    "_check_ale_bin_sizes",
    "extract_rules",
    "active_predictors",
    "num_trees",
    "rect_split_to_expr",
    "combine_rule_elements",
    "rule_expression",
    "num_ensemble_members",
]
