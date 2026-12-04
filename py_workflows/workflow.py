"""Workflow composition facade.

Classes live in sibling modules (one class per file). This module re-exports
them, plus the helpers ``nested_fit`` looks up here at call time
(``validate_n_jobs``, ``Recipe``, ``parallel_map``, and the rest), so
``from py_workflows.workflow import ...`` and monkeypatches of those names
stay valid.

``py_backtest`` is not imported here.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Literal, Optional, Tuple, Union
import warnings

import pandas as pd

from py_parsnip import ModelFit, ModelSpec
from py_parsnip.utils.time_series_utils import (
    align_values_to_frame,
    attach_source_dates,
    restore_dates,
)
from py_recipes import PreparedRecipe, Recipe

from .calibration import cal_apply, estimate_calibrator, resolve_calibration_frames
from .conformal import aci_conformal_predict
from .economic_constraints import (
    attach_sign_columns,
    predictor_columns,
    spec_with_monotone_constraints,
    validate_expected_signs,
)
from .forecast_args import (
    arrange_forecast_index,
    attach_kept_columns,
    prepend_actuals,
    resolve_conf_level,
    resolve_horizon,
)
from .nested_fit import fit_nested as _fit_nested_owner
from .nested_workflow_fit import NestedWorkflowFit
from .parallel_utils import (
    check_windows_compatibility,
    format_parallel_info,
    parallel_map,
    validate_n_jobs,
)
from .postprocessor import Postprocessor, apply_postprocessor
from .supervised_steps import (  # re-exported; public Workflow API unchanged
    _SUPERVISED_STEP_TYPE_NAMES,
    _step_is_supervised,
)
from .workflow_fit import WorkflowFit, _estimate_fit_calibrator
from .workflow_spec import Workflow


def workflow() -> Workflow:
    """
    Create a new empty workflow.

    Returns:
        Empty Workflow ready for composition

    Examples:
        >>> wf = (
        ...     workflow()
        ...     .add_formula("sales ~ price + advertising")
        ...     .add_model(linear_reg(penalty=0.1).set_engine("sklearn"))
        ... )
        >>> wf_fit = wf.fit(train_data)
    """
    return Workflow()
