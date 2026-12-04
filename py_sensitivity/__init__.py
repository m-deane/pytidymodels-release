"""
py_sensitivity: Model sensitivity analysis for py-tidymodels.

Provides perturbation-based sensitivity analysis as a first-class API on
``ModelFit``, ``WorkflowFit``, ``NestedWorkflowFit``, and ``WorkflowSet``.

Supported methods (see ``SUPPORTED_METHODS``): PFI, PDP, ICE, ALE, OAT,
tornado, elasticity, scenario, Morris elementary effects, and related
plot helpers.

Public API
----------
- ``sensitivity(fit, data, method, ...)``: free-function dispatcher
- ``SensitivityResult``: tidy result dataclass
- ``PreprocessBridge``: low-level raw <-> baked translation utility
- ``VariableBinding``: resolution of a user-facing name to baked columns

Example
-------
>>> from py_parsnip import linear_reg
>>> from py_workflows import workflow
>>> wf = workflow().add_formula("sales ~ price + temp").add_model(linear_reg())
>>> wf_fit = wf.fit(train_df)
>>> result = wf_fit.sensitivity(test_df, method="pfi")
>>> print(result.scores[["feature", "importance", "rank"]])
"""

from py_sensitivity.compare import compare_sensitivity
from py_sensitivity.core import sensitivity, SUPPORTED_METHODS
from py_sensitivity.h_statistic import h_statistic
from py_sensitivity.plots import (
    curve_line,
    heatmap_2d,
    importance_bar,
    morris_ee_scatter,
    plot_importance_stability,
    plot_sensitivity,
    tornado_chart,
)
from py_sensitivity.stability import (
    ImportanceStability,
    build_importance_resamples,
    importance_over_resamples,
)
from py_sensitivity.exceptions import (
    SensitivityError,
    MissingHistoryBufferError,
    UnresolvedVariableError,
    IncompatibleMethodError,
)
from py_sensitivity.preprocess import PreprocessBridge, VariableBinding
from py_sensitivity.result import SensitivityResult
from py_sensitivity.caveats import sensitivity_caveats
from py_sensitivity.ts_utils import (
    is_raw_path_fit,
    is_time_series_fit,
    required_history_buffer,
    TIME_SERIES_MODEL_TYPES,
)

__version__ = "1.1.0"

__all__ = [
    "sensitivity",
    "compare_sensitivity",
    "SensitivityResult",
    "PreprocessBridge",
    "VariableBinding",
    "SensitivityError",
    "MissingHistoryBufferError",
    "UnresolvedVariableError",
    "IncompatibleMethodError",
    "is_time_series_fit",
    "is_raw_path_fit",
    "required_history_buffer",
    "TIME_SERIES_MODEL_TYPES",
    "SUPPORTED_METHODS",
    "sensitivity_caveats",
    "h_statistic",
    # Plot helpers
    "ImportanceStability",
    "importance_over_resamples",
    "build_importance_resamples",
    "plot_importance_stability",
    "plot_sensitivity",
    "importance_bar",
    "curve_line",
    "heatmap_2d",
    "tornado_chart",
    "morris_ee_scatter",
]
