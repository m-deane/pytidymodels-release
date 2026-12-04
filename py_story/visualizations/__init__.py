"""Visualization modules for py-story."""

from py_story.visualizations.importance_plots import plot_importance, plot_importance_comparison
from py_story.visualizations.relationship_plots import (
    plot_relationships,
    plot_single_relationship,
    plot_ice,
)
from py_story.visualizations.dashboard import create_dashboard
from py_story.visualizations.themes import (
    apply_theme,
    get_theme_colors,
    list_themes,
    create_custom_theme,
)
from py_story.visualizations.causal_graphs import (
    plot_causal_graph,
    compare_causal_graphs,
    identify_robust_causal_edges,
)
from py_story.visualizations.coefficient_plots import (
    plot_coefficient_forest,
    plot_coefficient_comparison,
    plot_vif_chart,
)
from py_story.visualizations.residual_plots import (
    plot_residuals_vs_fitted,
    plot_qq,
    plot_residual_histogram,
    plot_scale_location,
    plot_residual_diagnostics_panel,
    plot_residuals_vs_predictor,
)
from py_story.visualizations.variable_deepdive import (
    plot_variable_deepdive,
    plot_variable_comparison,
)
from py_story.visualizations.enhanced_dashboard import (
    create_enhanced_dashboard,
    create_stakeholder_summary,
    create_diagnostic_report,
)
from py_story.visualizations.model_comparison import (
    plot_model_metrics_comparison,
    plot_coefficient_comparison as plot_multi_model_coefficients,
    create_model_comparison_dashboard,
    plot_prediction_comparison,
    plot_model_ranking_table,
    plot_feature_importance_heatmap,
)

__all__ = [
    # Importance plots
    "plot_importance",
    "plot_importance_comparison",
    # Relationship plots
    "plot_relationships",
    "plot_single_relationship",
    "plot_ice",
    # Dashboard
    "create_dashboard",
    # Themes
    "apply_theme",
    "get_theme_colors",
    "list_themes",
    "create_custom_theme",
    # Causal graphs
    "plot_causal_graph",
    "compare_causal_graphs",
    "identify_robust_causal_edges",
    # Coefficient plots (NEW)
    "plot_coefficient_forest",
    "plot_coefficient_comparison",
    "plot_vif_chart",
    # Residual plots (NEW)
    "plot_residuals_vs_fitted",
    "plot_qq",
    "plot_residual_histogram",
    "plot_scale_location",
    "plot_residual_diagnostics_panel",
    "plot_residuals_vs_predictor",
    # Variable deep-dive (NEW)
    "plot_variable_deepdive",
    "plot_variable_comparison",
    # Enhanced dashboards (NEW)
    "create_enhanced_dashboard",
    "create_stakeholder_summary",
    "create_diagnostic_report",
    # Model comparison (NEW)
    "plot_model_metrics_comparison",
    "plot_multi_model_coefficients",
    "create_model_comparison_dashboard",
    "plot_prediction_comparison",
    "plot_model_ranking_table",
    "plot_feature_importance_heatmap",
]
