"""Grouped-analysis model ids for the comparison and details callbacks.

One id looks like ``wflow_id | group | model``. Grouped analysis replaces the
group with ``ALL`` and collapses the groups of one workflow into a single id.
The first time an id is seen is the order it is returned in.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

ModelId = str | None


def transform_model_ids_for_grouped_analysis(
    selected_models: str | Sequence[ModelId] | None,
) -> Any:
    """Replace the group segment with ``ALL`` and drop later duplicates.

    A string is one id. ``None`` and ``[]`` are returned unchanged. Entries
    that are ``None`` or ``"All"`` stay as they are. Two groups of the same
    workflow become one id, in the order the workflow first appeared.
    """
    if not selected_models:
        return selected_models
    if isinstance(selected_models, str):
        models: Sequence[ModelId] = [selected_models]
    else:
        models = selected_models

    ordered: list[ModelId] = []
    seen: set[ModelId] = set()
    for model_id in models:
        transformed = _to_grouped_id(model_id)
        if transformed in seen:
            continue
        seen.add(transformed)
        ordered.append(transformed)
    return ordered


def _to_grouped_id(model_id: ModelId) -> ModelId:
    if model_id is None or model_id == "All":
        return model_id
    parts = str(model_id).split(" | ")
    if len(parts) >= 3:
        return f"{parts[0]} | ALL | {parts[-1]}"
    if len(parts) == 2:
        return f"{parts[0]} | ALL | {parts[1]}"
    return model_id
