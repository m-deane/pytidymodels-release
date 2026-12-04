"""Selection helpers that lower layers can share.

``py_workflowsets`` imports desirability from here. This package does not
import ``py_workflowsets``.
"""

from py_recipes.selection.desirability import derringer_desirability
from py_recipes.selection.model_type import suggest_model_type

__all__ = ["derringer_desirability", "suggest_model_type"]
