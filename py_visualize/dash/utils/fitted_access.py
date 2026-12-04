"""Read fitted models through the public workflow accessors.

Dashboard model ids are ``wflow_id | model`` or ``wflow_id | group | model``.
The workflow id is resolved with ``WorkflowSetResults.get_fit``. A group id is
then resolved with ``NestedWorkflowFit.group_names`` and
``NestedWorkflowFit.get_group_fit``. Private result dicts and ``group_fits``
are not read.
"""

from typing import Any, Optional


def retrieve_fitted_model(workflow_results: Any, model_id: str) -> Any:
    """Return the fitted model for ``model_id``, or None when it cannot be resolved."""
    if workflow_results is None or model_id is None:
        return None

    parts = [part.strip() for part in str(model_id).split("|")]
    if len(parts) == 3:
        wflow_id, group_name = parts[0], parts[1]
    elif len(parts) == 2:
        wflow_id, group_name = parts[0], None
    else:
        return None
    if not wflow_id:
        return None

    fit = _call_get_fit(workflow_results, wflow_id)
    if fit is None or group_name is None:
        return fit

    resolved_group = _resolve_group(fit, group_name)
    if resolved_group is None:
        return None
    return _call_get_group_fit(fit, resolved_group)


def _call_get_fit(workflow_results: Any, wflow_id: str) -> Any:
    getter = getattr(workflow_results, "get_fit", None)
    if not callable(getter):
        return None
    try:
        return getter(wflow_id)
    except (KeyError, LookupError, ValueError):
        return None


def _raw_group_names(fit: Any) -> list:
    try:
        names = getattr(fit, "group_names", None)
    except (TypeError, ValueError, AttributeError):
        return []
    if names is None:
        return []
    try:
        return list(names)
    except TypeError:
        return []


def _resolve_group(fit: Any, group_name: str) -> Optional[Any]:
    names = _raw_group_names(fit)
    if group_name in names:
        return group_name
    for name in names:
        if str(name) == str(group_name):
            return name
    return None


def _call_get_group_fit(fit: Any, group_name: Any) -> Any:
    getter = getattr(fit, "get_group_fit", None)
    if not callable(getter):
        return None
    try:
        return getter(group_name)
    except (KeyError, LookupError, ValueError):
        return None
