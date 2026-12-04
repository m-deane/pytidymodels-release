"""
py-tune: Hyperparameter tuning for py-tidymodels

Provides tidymodels-style hyperparameter optimization with grid search,
racing methods, and advanced optimization algorithms.
"""

import sys
import types

from .tune import (
    # Parameter Markers
    tune,
    TuneParameter,
    # Integer parameter names (shared across all tuning methods)
    INT_PARAMS,
    # Grid Generation
    grid_regular,
    grid_random,
    # Tuning Functions
    fit_resamples,
    tune_grid,
    tune_random,
    # Results
    TuneResults,
    # Workflow Finalization (wrapper; implementation lives in finalize.py)
    finalize_workflow,
)

from .finalize import (
    finalize_model,
    finalize_recipe,
    fit_best,
)

from .tunable import tunable

from .resample_weights import (
    add_resample_weights,
    calculate_resample_weights,
    extract_resample_weights,
)

from .last_fit import (
    LastFitControl,
    LastFitResults,
    control_last_fit,
    last_fit,
)

from .racing import (
    # Racing Control
    RaceControl,
    control_race,
    # Statistical Tests
    filter_parameters_anova,
    filter_parameters_bt,
)

from .tune_race_anova import (
    # Racing Methods
    tune_race_anova,
)

from .tune_race_win_loss import (
    tune_race_win_loss,
)

from .sim_anneal import (
    # Simulated Annealing
    tune_sim_anneal,
    SimAnnealControl,
    control_sim_anneal,
)

from .bayes import (
    # Bayesian Optimization
    tune_bayes,
    BayesControl,
    control_bayes,
)

from .genetic import (
    # Genetic Algorithm
    tune_genetic,
    GeneticControl,
    control_genetic,
)

from .selection import DesirabilityGoal, SelectionRule, select_by_desirability

from .nested import (
    # Nested (outer x inner) tuning
    TUNERS,
    NestedFoldRecord,
    NestedTuneResults,
    nested_tune,
    nested_tune_grid,
    nested_tune_random,
    nested_tune_bayes,
    nested_tune_race_anova,
    nested_tune_race_win_loss,
    nested_tune_sim_anneal,
    nested_tune_genetic,
    nested_fit_resamples,
    NestedFinalFit,
    NestedWorkflowMismatchError,
    nested_final_fit,
    extract_procedure,
)

__all__ = [
    # Parameter Markers
    "tune",
    "TuneParameter",
    # Grid Generation
    "grid_regular",
    "grid_random",
    # Tuning Functions
    "fit_resamples",
    "tune_grid",
    "tune_random",
    "tune_race_anova",
    "tune_race_win_loss",
    "tune_sim_anneal",
    "tune_bayes",
    # Results
    "TuneResults",
    # Racing Control
    "RaceControl",
    "control_race",
    "filter_parameters_anova",
    "filter_parameters_bt",
    # Simulated Annealing Control
    "SimAnnealControl",
    "control_sim_anneal",
    # Bayesian Optimization Control
    "BayesControl",
    "control_bayes",
    # Genetic Algorithm Control
    "GeneticControl",
    "control_genetic",
    "tune_genetic",
    # Workflow Finalization
    "finalize_workflow",
    "finalize_model",
    "finalize_recipe",
    "fit_best",
    # Tunable parameter declarations
    "tunable",
    # Resample weights (tune 2.1.0)
    "add_resample_weights",
    "calculate_resample_weights",
    "extract_resample_weights",
    # Final fit on the analysis set, scored on the assessment set
    "last_fit",
    "control_last_fit",
    "LastFitControl",
    "LastFitResults",
    # Nested (outer x inner) tuning
    "SelectionRule",
    "DesirabilityGoal",
    "select_by_desirability",
    "TUNERS",
    "NestedFoldRecord",
    "NestedTuneResults",
    "nested_tune",
    "nested_tune_grid",
    "nested_tune_random",
    "nested_tune_bayes",
    "nested_tune_race_anova",
    "nested_tune_race_win_loss",
    "nested_tune_sim_anneal",
    "nested_tune_genetic",
    "nested_fit_resamples",
    "NestedFinalFit",
    "NestedWorkflowMismatchError",
    "nested_final_fit",
    "extract_procedure",
]

__version__ = "1.1.0"

# ``from py_tune.tune_grid import TuneResults`` loads the shim submodule and
# the import system then assigns that module onto this package, replacing the
# ``tune_grid`` function. Later ``py_tune.tune_grid(...)`` raises
# ``TypeError: 'module' object is not callable``. Return the function when the
# stored value is that submodule. An explicit replacement (monkeypatch) is
# left in place.
_tune_grid_fn = tune_grid


class _PyTuneModule(types.ModuleType):
    def __getattribute__(self, name):
        if name == "tune_grid":
            stored = super().__getattribute__(name)
            if isinstance(stored, types.ModuleType):
                return _tune_grid_fn
            return stored
        return super().__getattribute__(name)


sys.modules[__name__].__class__ = _PyTuneModule
