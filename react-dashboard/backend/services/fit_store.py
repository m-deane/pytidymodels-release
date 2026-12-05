"""Persist nested fits without a second copy of their per-group fits.

A nested run saves two files. ``{job}_fitted.pkl`` maps ``"{wf_id}__{group}"``
(and ``wf_id``) to each group's ``WorkflowFit``, and ``{job}_nested.pkl`` maps
``wf_id`` to the ``NestedWorkflowFit``, whose ``group_fits`` are those same
objects. Pickling both in full stored every per-group model twice (383 MB plus
388 MB for a 24-group random forest run).

``dump_nested_fits`` writes the nested file with each per-group fit that is
already in ``{job}_fitted.pkl`` replaced by a ``FittedRef`` naming its key, and
``load_nested_fits`` puts the fits back from ``{job}_fitted.pkl``. A nested file
written before this module, which holds the fits themselves, loads unchanged.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import joblib


@dataclass(frozen=True)
class FittedRef:
    """Stands in for a per-group fit stored under ``key`` in ``{job}_fitted.pkl``."""

    key: str


def fitted_path_for(nested_path: Path) -> Path:
    """``{job}_fitted.pkl`` beside ``{job}_nested.pkl``."""
    name = nested_path.name
    if not name.endswith("_nested.pkl"):
        raise ValueError(f"Not a nested fits file: {name}")
    return nested_path.with_name(name[: -len("_nested.pkl")] + "_fitted.pkl")


def dump_nested_fits(
    nested_fits: Dict[str, Any], fitted_workflows: Dict[str, Any], path: Path
) -> int:
    """Write ``nested_fits`` to ``path`` with shared per-group fits as references.

    A group fit is replaced only when ``fitted_workflows["{wf_id}__{group}"]``
    is that very object, so the reference always resolves to the same fit. The
    objects passed in are not changed. Returns how many fits were referenced.
    """
    stored: Dict[str, Any] = {}
    n_refs = 0
    for wf_id, nested in nested_fits.items():
        group_fits = getattr(nested, "group_fits", None)
        if not isinstance(group_fits, dict):
            stored[wf_id] = nested
            continue
        slim_groups = {}
        for group, wf_fit in group_fits.items():
            key = f"{wf_id}__{group}"
            if fitted_workflows.get(key) is wf_fit:
                slim_groups[group] = FittedRef(key)
                n_refs += 1
            else:
                slim_groups[group] = wf_fit
        slim = copy.copy(nested)
        slim.group_fits = slim_groups
        stored[wf_id] = slim
    try:
        joblib.dump(stored, path)
    except Exception:
        Path(path).unlink(missing_ok=True)
        raise
    return n_refs


def load_nested_fits(nested_path: Path, fitted_path: Optional[Path] = None) -> Any:
    """Load ``{job}_nested.pkl``, resolving any ``FittedRef`` from ``{job}_fitted.pkl``.

    Raises ``FileNotFoundError`` when a reference needs ``{job}_fitted.pkl`` and
    it is missing, and ``KeyError`` when that file lacks a referenced key.
    """
    nested_fits = joblib.load(nested_path)
    if not isinstance(nested_fits, dict):
        return nested_fits
    refs = [
        nested
        for nested in nested_fits.values()
        if isinstance(getattr(nested, "group_fits", None), dict)
        and any(isinstance(v, FittedRef) for v in nested.group_fits.values())
    ]
    if not refs:
        return nested_fits
    fitted_path = Path(fitted_path) if fitted_path is not None else fitted_path_for(nested_path)
    if not fitted_path.exists():
        raise FileNotFoundError(
            f"{Path(nested_path).name} refers to per-group fits in {fitted_path.name}, "
            "which is missing."
        )
    fitted_workflows = joblib.load(fitted_path)
    for nested in refs:
        resolved = {}
        for group, value in nested.group_fits.items():
            if isinstance(value, FittedRef):
                if value.key not in fitted_workflows:
                    raise KeyError(
                        f"{fitted_path.name} has no fit '{value.key}' that "
                        f"{Path(nested_path).name} refers to."
                    )
                resolved[group] = fitted_workflows[value.key]
            else:
                resolved[group] = value
        nested.group_fits = resolved
    return nested_fits


# Result-metadata key listing the fits the run could not save to
# ``{job}_fitted.pkl``: ``[{"key", "wflow_id", "error"}]``.
SAVE_FAILURES_KEY = "fit_save_failures"


def fit_save_failure(results: Any, wf_id: str, group: Optional[str] = None) -> Optional[str]:
    """Why the run could not save the fit of ``wf_id`` (and ``group``), or None.

    Reads the failures the executor records in the result metadata. A nested
    model's per-group fit is stored under ``"{wf_id}__{group}"``; with no group
    any of that workflow's saved keys counts.
    """
    if not isinstance(results, dict):
        return None
    failures = (results.get("metadata") or {}).get(SAVE_FAILURES_KEY) or []
    wanted = {wf_id, f"{wf_id}__{group}"} if group else {wf_id}
    for failure in failures:
        if not isinstance(failure, dict):
            continue
        key = str(failure.get("key", ""))
        if key in wanted or (not group and failure.get("wflow_id") == wf_id):
            model = failure.get("model_type") or "this"
            return (
                f"The fitted {model} model could not be saved when the run finished "
                f"({failure.get('error') or 'unknown error'}), so it cannot be used "
                "after the run."
            )
    return None
