"""
ModelSpec and ModelFit: public import path.

The implementation is split across sibling modules:

- ``spec`` — ``ModelSpec`` and fit-time default resolution
- ``fit`` — ``ModelFit`` and ``NestedModelFit`` (``glance`` / ``augment`` methods)
- ``broom`` — broom-style ``glance()`` and ``augment()``
- ``conformal`` — conformal prediction
- ``explain`` — SHAP explain bridges
- ``optional_methods`` — sensitivity and MLflow bridges

Import these names from here (or from ``py_parsnip``). ``_resolve_spec_for_fit``
stays on this module because family tests use it as the activation signal.
"""

from py_parsnip.spec import (
    ModelSpec,
    _derive_fit_time_context,
    _resolve_spec_for_fit,
)
from py_parsnip.fit import ModelFit, NestedModelFit, _restore_prediction_row_labels

__all__ = [
    "ModelSpec",
    "ModelFit",
    "NestedModelFit",
    "_derive_fit_time_context",
    "_resolve_spec_for_fit",
    "_restore_prediction_row_labels",
]
