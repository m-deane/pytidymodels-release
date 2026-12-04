"""
MCP tool annotations (F-26): one table, applied at registration time.

Annotations are hints that let an MCP host skip the approval prompt for a
catalogue lookup while still asking before a call that changes state.

Classification rule (MCP spec semantics, not "cheap vs expensive"):

* **read-only** -- the tool changes neither the server's registries
  (datasets, models, workflows) nor any file, and reaches no external system.
  Filling the ``extract_outputs`` results cache counts as read-only (a
  transparent memo of a pure function of a stored model). Heavy but
  stateless computations (tunes, comparisons, backtests, sensitivity) are
  read-only too; they are bounded by ``COMPUTATION_TIMEOUT_SECONDS`` instead.
* **mutating** -- registers, replaces or edits stored objects, writes files,
  or logs to an external tracker. ``destructiveHint`` is True when the call
  can overwrite or replace something that already exists; ``idempotentHint``
  is True when repeating the call with the same arguments has no further
  effect; ``openWorldHint`` is True when the tool talks to a system outside
  this server (MLflow).

Every registered tool must appear in exactly one table;
``tests/test_mcp/test_annotations_and_counts.py`` enforces this.
"""

from __future__ import annotations

import logging

from mcp.types import ToolAnnotations

logger = logging.getLogger("py_mcp.annotations")

READ_ONLY_TOOLS = frozenset(
    {
        # catalogue / metadata
        "list_models",
        "list_skills",
        "get_model_info",
        "list_engines",
        "list_recipe_steps",
        "list_metrics",
        "list_conformal_methods",
        "list_forecast_frequencies",
        "list_automl_presets",
        "list_workflow_templates",
        "list_feature_selection_steps",
        "get_available_engines",
        "list_selectors",
        "get_engine_capabilities",
        # inspection of stored objects
        "list_registered_datasets",
        "list_datasets_info",
        "explore_dataset",
        "profile_for_modeling",
        "list_workflows",
        "inspect_workflow",
        "get_recipe_info",
        "list_registered_models",
        "extract_outputs",
        "export_results",  # returns CSV text; writes no file
        "export_workflow_sql",
        "bake_preview",
        "extract_preprocessed_data",
        "juice_recipe",
        "print_recipe",
        # stateless helpers / validators
        "build_recipe",  # preview only, the recipe is not stored
        "validate_recipe",
        "validate_workflow",
        "generate_formula",
        "generate_formula_combinations",
        "generate_recipe_grid",
        "recommend_recipe_steps",
        "plan_resamples",
        "check_causal_assumptions",
        "estimate_treatment_effect",
        "list_dataset_snapshots",
        "set_model_engine",  # shows a new spec; the stored model is unchanged
        # predictions, evaluation and reports on stored models
        "predict_new_data",
        "evaluate_model",
        "generate_forecast",
        "forecast_nested",
        "reconcile_forecasts",
        "compute_conformal_intervals",
        "what_if_predict",
        "compare_forecasts",
        "compare_conformal_methods",
        "compare_models_diebold_mariano",
        "generate_model_story",
        "generate_storyset",
        "generate_model_card",
        "detect_data_drift",
        "variable_report",
        "explain_with_shap",
        "explain_partial_effects",
        "get_plot",
        "plot_grouped_forecast_summary",
        "sensitivity_run",
        "sensitivity_importance",
        "importance_stability",
        "sensitivity_curves",
        "sensitivity_scenario",
        "optimize_inputs",
        "list_optimize_engines",
        "run_signal_workflow",
        "tidy_model",
        "glance_model",
        "augment_model",
        "multi_predict_model",
        "forecast_table_model",
        # workflow-set read-outs
        "rank_workflowset",
        "collect_workflowset_metrics",
        "collect_predictions_workflowset",
        "autoplot_workflowset",
        "extract_model_comparison",
        "extract_best_workflow_nested",
        "compare_conformal_workflowset",
        "filter_coefficients",
        "filter_stats",
        "filter_models_combined",
        "model_selection_report",
        # stateless computations (fit, score, discard)
        "tune_hyperparameters",
        "run_nested_tuning",
        "compare_workflows",
        "run_backtest",
        "run_vintage_backtest",
        "fit_stacks",
    }
)

# name -> (destructive, idempotent, open_world)
MUTATING_TOOLS: dict[str, tuple[bool, bool, bool]] = {
    # new dataset/model registry entries: destructive because a full registry
    # evicts its least-recently-used entry (MAX_DATASETS / MAX_MODELS)
    "load_dataset": (True, False, False),
    "transform_dataset": (True, False, False),
    "build_and_fit_workflow": (True, False, False),
    "fit_workflow": (True, False, False),
    "fit_nested_workflow": (True, False, False),
    "fit_workflowset_models": (True, False, False),
    # new workflow entries (unbounded dict, nothing is evicted or overwritten)
    "create_workflow": (False, False, False),
    "create_workflowset": (False, False, False),
    "create_workflow_from_template": (False, False, False),
    "from_cross_workflowset": (False, False, False),
    "prep_recipe": (False, False, False),
    # edit a stored workflow in place
    "add_formula": (True, False, False),
    "add_recipe": (True, False, False),
    "add_model": (True, False, False),
    "add_postprocessor": (True, False, False),
    "add_step": (False, False, False),  # appends a step
    # replace a workflow set's stored results
    "fit_workflowset": (True, True, False),
    "fit_workflowset_nested": (True, True, False),
    "fit_workflowset_global": (True, True, False),
    # external system
    "log_workflow_to_mlflow": (False, False, True),
    # formula search: writes (and, without resume, replaces) its state file
    "run_formula_search": (True, False, False),
    "cancel_formula_search": (False, True, False),
    # snapshots: write a new immutable file each call / add a registry entry
    "snapshot_registered_dataset": (False, False, False),
    "load_dataset_snapshot": (True, False, False),  # may evict the LRU dataset
}


def _title(name: str) -> str:
    return name.replace("_", " ").capitalize()


def annotations_for(name: str) -> ToolAnnotations | None:
    """The ToolAnnotations for a tool name, or None (with a warning) if unclassified."""
    if name in READ_ONLY_TOOLS:
        return ToolAnnotations(
            title=_title(name),
            readOnlyHint=True,
            idempotentHint=True,
            openWorldHint=False,
        )
    if name in MUTATING_TOOLS:
        destructive, idempotent, open_world = MUTATING_TOOLS[name]
        return ToolAnnotations(
            title=_title(name),
            readOnlyHint=False,
            destructiveHint=destructive,
            idempotentHint=idempotent,
            openWorldHint=open_world,
        )
    logger.warning("Tool %r has no annotation classification in py_mcp.annotations", name)
    return None
