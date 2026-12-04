"""
py-workflows: Workflow composition for py-tidymodels

Provides tools for composing preprocessing and models into complete pipelines.

Main Components:
    workflow(): Create a new workflow
    Workflow: Immutable workflow specification
    WorkflowFit: Fitted workflow with trained model

Example:
    >>> from py_workflows import workflow
    >>> from py_parsnip import linear_reg
    >>>
    >>> # Create and fit workflow
    >>> wf = (
    ...     workflow()
    ...     .add_formula("sales ~ price + advertising")
    ...     .add_model(linear_reg().set_engine("sklearn"))
    ... )
    >>> wf_fit = wf.fit(train_data)
    >>>
    >>> # Predict and evaluate
    >>> predictions = wf_fit.predict(test_data)
    >>> wf_fit = wf_fit.evaluate(test_data)
    >>> outputs, coefficients, stats = wf_fit.extract_outputs()
"""

from py_workflows.workflow import workflow, Workflow, WorkflowFit, NestedWorkflowFit
from py_workflows.export import to_sql, workflow_to_script
from py_workflows.calibration import Calibrator, cal_apply
from py_workflows.postprocessor import Postprocessor, bound_prediction
from py_workflows.iteration_state import IterationState
from py_recipes.errors import MissingOutcomeError
from py_workflows.history_bake import recipe_needs_history, bake_with_history
from py_workflows.multi_horizon import fit_direct_multi_horizon
from py_workflows.forecast_table import ForecastTable, forecast_table

__all__ = [
    "workflow",
    "Workflow",
    "WorkflowFit",
    "NestedWorkflowFit",
    "Postprocessor",
    "bound_prediction",
    "Calibrator",
    "cal_apply",
    "IterationState",
    "MissingOutcomeError",
    "recipe_needs_history",
    "bake_with_history",
    "fit_direct_multi_horizon",
    "ForecastTable",
    "forecast_table",
    "to_sql",
    "workflow_to_script",
]

__version__ = "1.1.0"
