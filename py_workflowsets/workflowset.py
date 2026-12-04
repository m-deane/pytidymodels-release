"""WorkflowSet facade.

Classes live in sibling modules. This module re-exports them and the helpers
that used to be defined here, so ``from py_workflowsets.workflowset import ...``
and monkeypatches of ``parallel_map`` / ``validate_n_jobs`` stay valid.

``py_backtest`` is not imported here. ``WorkflowSet.fit_backtests`` and
``fit_backtests_grouped`` import it inside the method (see ``workflow_set.py``).
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from py_workflows.nested_fit import fit_nested as _fit_nested_owner

from .backtest_align import (  # re-exported; public WorkflowSet API unchanged
    _align_backtest_truth,
    _compute_metrics_with_train,
    _trim_to_common_length,
)
from .derringer import (  # re-exported; public WorkflowSet API unchanged
    _derringer_desirability,
    _merge_extra_metrics,
    _sample_uncertain,
)
from .metric_set import MetricSet, _resolve_primary_metric
from .parallel_utils import (
    align_truth_to_baked,
    check_windows_compatibility,
    format_parallel_info,
    parallel_map,
    suppress_all_warnings,
    validate_n_jobs,
)
from .ranking import _MINIMIZE_METRICS, _is_lower_better, _weighted_rank
from .tune_fanout import (  # re-exported; public WorkflowSet API unchanged
    _build_tune_work_items,
    _collect_tune_parallel_results,
    _per_workflow_dict,
    _run_tune_workflows_parallel,
)
from .workflow_set import WorkflowSet
from .workflow_set_nested_resamples import WorkflowSetNestedResamples
from .workflow_set_nested_results import WorkflowSetNestedResults
from .workflow_set_results import WorkflowSetResults
