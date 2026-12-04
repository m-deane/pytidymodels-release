"""Rollup of features retained by selection steps on a prepared recipe."""

from __future__ import annotations

from typing import Any, Dict, List, Optional


def features_from_step(step: Any) -> Optional[List[str]]:
    """Return selected/kept columns from a prepared selection step, if any."""
    for attr in (
        "selected_features_",
        "_selected_features",
        "selected_features",
        "columns_to_keep",
        "kept_columns",
        "kept_vars",
        "variables_kept",
    ):
        if not hasattr(step, attr):
            continue
        val = getattr(step, attr)
        if callable(val):
            try:
                val = val()
            except TypeError:
                continue
        if val is None:
            continue
        if isinstance(val, dict):
            return [str(k) for k in val.keys()]
        try:
            return [str(x) for x in list(val)]
        except TypeError:
            continue
    return None


def collect_selected_features(prepared_steps: list) -> Dict[str, List[str]]:
    """Map ``{index_StepClass: [columns]}`` for every selection-like step."""
    out: Dict[str, List[str]] = {}
    for i, step in enumerate(prepared_steps or []):
        feats = features_from_step(step)
        if feats is None:
            continue
        name = step.__class__.__name__
        out[f"{i}_{name}"] = feats
    return out
