"""Public ``Recipe.step_*`` methods.

``Recipe`` inherits :class:`RecipeStepFrontDoor`. Each mixin module holds one
slice of the front door so a single file is not the whole step API. Names and
signatures match the methods that used to be defined on ``Recipe`` itself.
"""

from py_recipes.front_door.row_ops import RecipeStepsRowOps
from py_recipes.front_door.normalization import RecipeStepsNormalization
from py_recipes.front_door.encoding import RecipeStepsEncoding
from py_recipes.front_door.imputation import RecipeStepsImputation
from py_recipes.front_door.feature_engineering import RecipeStepsFeatureEngineering
from py_recipes.front_door.timeseries import RecipeStepsTimeseries
from py_recipes.front_door.filtering import RecipeStepsFiltering
from py_recipes.front_door.filter_supervised import RecipeStepsFilterSupervised
from py_recipes.front_door.selection_importance import RecipeStepsSelectionImportance
from py_recipes.front_door.discretization import RecipeStepsDiscretization
from py_recipes.front_door.timeseries_transform import RecipeStepsTimeseriesTransform
from py_recipes.front_door.ensemble_selection import RecipeStepsEnsembleSelection
from py_recipes.front_door.selection_causal import RecipeStepsSelectionCausal
from py_recipes.front_door.selection_regularized import RecipeStepsSelectionRegularized
from py_recipes.front_door.financial import RecipeStepsFinancial
from py_recipes.front_door.selection_advanced import RecipeStepsSelectionAdvanced
from py_recipes.front_door.selection_panel import RecipeStepsSelectionPanel


class RecipeStepFrontDoor(
    RecipeStepsRowOps,
    RecipeStepsNormalization,
    RecipeStepsEncoding,
    RecipeStepsImputation,
    RecipeStepsFeatureEngineering,
    RecipeStepsTimeseries,
    RecipeStepsFiltering,
    RecipeStepsFilterSupervised,
    RecipeStepsSelectionImportance,
    RecipeStepsDiscretization,
    RecipeStepsTimeseriesTransform,
    RecipeStepsEnsembleSelection,
    RecipeStepsSelectionCausal,
    RecipeStepsSelectionRegularized,
    RecipeStepsFinancial,
    RecipeStepsSelectionAdvanced,
    RecipeStepsSelectionPanel,
):
    """Every ``Recipe.step_*`` method, grouped by mixin."""


def front_door_step_names():
    """Step method names defined directly on the front-door mixins."""
    names = []
    for base in RecipeStepFrontDoor.__bases__:
        for name, value in base.__dict__.items():
            if name.startswith("step_") and callable(value):
                names.append(name)
    return names
