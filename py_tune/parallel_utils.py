"""
Loky-based parallel processing utilities for py-tune.

This module re-exports all parallel utilities from the canonical
implementation in py_workflows.parallel_utils to avoid code duplication
and maintain correct dependency direction (higher layers import lower ones).
"""

from py_workflows.parallel_utils import (
    get_cpu_count,
    get_n_workers,
    validate_n_jobs,
    format_parallel_info,
    parallel_map,
    parallel_starmap,
    suppress_all_warnings,
    tqdm_joblib,
    get_joblib_backend,
    check_windows_compatibility,
    align_truth_to_baked,
)

__all__ = [
    "get_cpu_count",
    "get_n_workers",
    "validate_n_jobs",
    "format_parallel_info",
    "parallel_map",
    "parallel_starmap",
    "suppress_all_warnings",
    "tqdm_joblib",
    "get_joblib_backend",
    "check_windows_compatibility",
    "align_truth_to_baked",
]
