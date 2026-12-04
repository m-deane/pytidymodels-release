"""
py_core — Layer 0 foundation utilities for py-tidymodels.

This package sits below py_hardhat (Layer 1) in the dependency graph: it
imports nothing from any other ``py_*`` package and provides cross-cutting,
dependency-free primitives that higher layers build on.

Currently it hosts the immutable-collection helpers used to make Blueprint and
ModelSpec truly immutable while staying picklable, and the generated model /
recipe-step catalog (``list_models``, ``list_steps``).
``numeric_clean.clean_numeric_frame`` is the shared body for the private
SHAP and story cleaners. Import that module directly. It is not re-exported
here, so this package init does not load pandas.
``worker_threads`` holds the loky start-method and per-worker thread-cap
helpers shared by ``py_workflows.parallel_utils`` and py_recipes' own joblib
pools. Import that module directly as well.
"""

from py_core.catalog import list_models, list_steps
from py_core.immutable import _deep_freeze_dict, _deep_freeze_value, _unfreeze

__all__ = [
    "_deep_freeze_dict",
    "_deep_freeze_value",
    "_unfreeze",
    "list_models",
    "list_steps",
]
