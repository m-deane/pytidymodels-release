"""
py-workflowsets: Multi-model comparison for py-tidymodels

Provides WorkflowSet for comparing multiple workflows across different
preprocessing strategies and model specifications.
"""

from py_workflowsets.workflowset import (
    WorkflowSet,
    WorkflowSetResults,
    WorkflowSetNestedResults,
    WorkflowSetNestedResamples,
)
from py_workflowsets.formula_generator import (
    generate_formula_combinations,
    leave_out_formula_vars,
)
from py_workflowsets.recipe_generator import (
    generate_recipe_combinations,
    generate_recipe_grid,
    count_recipe_combinations,
    all_combinations,
)
from py_workflowsets.auto_ml import auto_ml, AutoMLResults
from py_workflowsets.templates import (
    core_tabular_workflowset,
    hybrid_ts_workflowset,
    list_templates,
    workflowset_from_template,
)
from py_workflowsets.nested_tune import (
    NestedTuneGroupResults,
    WorkflowSetNestedTuneResults,
    nested_tune_per_group,
)
from py_workflowsets.nested_workflow_map import (
    MAP_ORCHESTRATORS,
    NestedResultsSet,
    nested_workflow_map,
)
from py_workflowsets.iterative_search import (
    IterativeSearchResults,
    iterative_search,
)

__all__ = [
    "WorkflowSet",
    "WorkflowSetResults",
    "WorkflowSetNestedResults",
    "WorkflowSetNestedResamples",
    "generate_formula_combinations",
    "leave_out_formula_vars",
    "generate_recipe_combinations",
    "generate_recipe_grid",
    "count_recipe_combinations",
    "all_combinations",
    "auto_ml",
    "AutoMLResults",
    "core_tabular_workflowset",
    "hybrid_ts_workflowset",
    "list_templates",
    "workflowset_from_template",
    "iterative_search",
    "IterativeSearchResults",
    "nested_tune_per_group",
    "NestedTuneGroupResults",
    "WorkflowSetNestedTuneResults",
    "nested_workflow_map",
    "NestedResultsSet",
    "MAP_ORCHESTRATORS",
]

__version__ = "1.1.0"
