"""
py-rsample: Time series resampling and cross-validation

Provides tools for creating train/test splits for time series data with
support for rolling/expanding windows and period parsing.

Main Functions:
    initial_time_split: Create single chronological train/test split
    initial_validation_split: Random train/validation/test split
    initial_validation_time_split: Ordered train/validation/test split
    validation_set: One-split rset for tuning on the validation rows
    make_splits, manual_rset: Build an rset from explicit analysis/assessment indices
    internal_calibration_split: Inner analysis/calibration cut of one analysis set
    time_series_cv: Create multiple CV folds with rolling/expanding windows
    sliding_window, sliding_index, sliding_period: rsample sliding resamples
    purged_cv: Blocked K-fold with a purge and embargo around each test block
    combinatorial_purged_cv: C(N, k) purged splits plus the backtest path map
    walk_forward_cv: Expanding walk-forward, one cross-section per rebalance date
    nested_resamples: Outer x inner nested CV design, inner indices on parent rows

Main Classes:
    Split: Immutable split with train/test indices
    RSplit: Wrapper providing training()/testing() methods
    TimeSeriesCV: Iterable container of CV splits

Example:
    >>> from py_rsample import initial_time_split, time_series_cv
    >>>
    >>> # Simple train/test split
    >>> split = initial_time_split(data, prop=0.75, date_column="date")
    >>> train = split.training()
    >>> test = split.testing()
    >>>
    >>> # Cross-validation with expanding window
    >>> cv = time_series_cv(
    ...     data=data,
    ...     date_column="date",
    ...     initial="2 years",
    ...     assess="3 months",
    ...     cumulative=True
    ... )
    >>> for fold in cv:
    ...     train = fold.training()
    ...     test = fold.testing()
"""

from py_rsample.split import Split, RSplit, analysis, assessment, testing, training
from py_rsample.initial_split import initial_time_split
from py_rsample.validation_split import (
    InitialValidationSplit,
    ValSplit,
    ValidationSet,
    initial_validation_split,
    initial_validation_time_split,
    validation,
    validation_set,
)
from py_rsample.manual import ManualRSet, make_splits, manual_rset
from py_rsample.time_series_cv import (
    time_series_cv,
    time_series_nested_cv,
    time_series_global_cv,
    TimeSeriesCV,
)
from py_rsample.vfold_cv import vfold_cv, group_vfold_cv, VFoldCV
from py_rsample.purged_cv import purged_cv, PurgedCV
from py_rsample.combinatorial_purged_cv import (
    CPCVSplit,
    CombinatorialPurgedCV,
    combinatorial_purged_cv,
    cpcv_groups,
    cpcv_path_map,
    cpcv_splits,
    n_cpcv_paths,
)
from py_rsample.walk_forward_cv import WalkForwardCV, walk_forward_cv
from py_rsample.sliding import (
    SlidingResamples,
    sliding_index,
    sliding_period,
    sliding_window,
)
from py_rsample.audit import audit_resamples, ResampleAudit, AuditFinding
from py_rsample.nested import NestedDesignError, NestedResamples, nested_resamples
from py_rsample.calibration_split import (
    InternalCalibrationSplit,
    calibration,
    get_split_args,
    internal_calibration_split,
)

# Alias for non-time-series data (matches R's rsample API)
initial_split = initial_time_split

__all__ = [
    "Split",
    "RSplit",
    "training",
    "testing",
    "analysis",
    "assessment",
    "validation",
    "initial_split",
    "initial_time_split",
    "initial_validation_split",
    "initial_validation_time_split",
    "InitialValidationSplit",
    "validation_set",
    "ValidationSet",
    "ValSplit",
    "make_splits",
    "manual_rset",
    "ManualRSet",
    "time_series_cv",
    "time_series_nested_cv",
    "time_series_global_cv",
    "TimeSeriesCV",
    "vfold_cv",
    "group_vfold_cv",
    "VFoldCV",
    "purged_cv",
    "PurgedCV",
    "combinatorial_purged_cv",
    "CombinatorialPurgedCV",
    "CPCVSplit",
    "cpcv_groups",
    "cpcv_splits",
    "cpcv_path_map",
    "n_cpcv_paths",
    "walk_forward_cv",
    "WalkForwardCV",
    "sliding_window",
    "sliding_index",
    "sliding_period",
    "SlidingResamples",
    "audit_resamples",
    "ResampleAudit",
    "AuditFinding",
    "nested_resamples",
    "NestedResamples",
    "NestedDesignError",
    "internal_calibration_split",
    "InternalCalibrationSplit",
    "calibration",
    "get_split_args",
]

__version__ = "1.1.0"
