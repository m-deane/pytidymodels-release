"""JSON record of a ModelStory.

Callers that want structured claims, including an MCP tool, can write this
file instead of parsing the narrative. Figures are left out.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

_IMPORTANCE_COLUMNS = (
    "feature",
    "importance",
    "rank",
    "importance_category",
    "importance_category_share",
    "importance_share",
    "coefficient",
    "permutation_importance",
)


def _cell(value: Any) -> Any:
    if value is None or value is pd.NA:
        return None
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if math.isnan(number) or math.isinf(number):
            return None
        return number
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)


def _importance_records(frame: Optional[pd.DataFrame], top_n: int) -> list:
    if frame is None or len(frame) == 0:
        return []
    columns = [name for name in _IMPORTANCE_COLUMNS if name in frame.columns]
    if not columns:
        columns = list(frame.columns)
    records = []
    for row in frame.loc[:, columns].head(top_n).to_dict(orient="records"):
        records.append({key: _cell(val) for key, val in row.items()})
    return records


def story_to_dict(
    story: Any,
    *,
    top_n: int = 10,
    include_summary: bool = True,
    include_feature_stories: bool = True,
) -> dict:
    """Build the JSON-ready record for ``story``.

    Parameters
    ----------
    story : ModelStory
        Story to read. Importance is computed when it has not been cached.
    top_n : int
        Importance rows and feature stories to keep.
    include_summary, include_feature_stories : bool
        Skip the narrative strings when the caller only wants the tables.
    """
    importance = getattr(story, "_importance", None)
    if importance is None:
        importance = story.analyze_importance(top_n=top_n)
    model_type = None
    getter = getattr(story, "_get_model_type", None)
    if callable(getter):
        model_type = getter()
    n_rows = None
    data = getattr(story, "data", None)
    if data is not None:
        n_rows = int(len(data))
    payload = {
        "target": story.target_col,
        "model_type": model_type,
        "n_rows": n_rows,
        "importance": _importance_records(importance, top_n),
        "sensitivity_caveats": list(story.sensitivity_caveats()),
    }
    if include_summary:
        payload["executive_summary"] = story.generate_executive_summary()
    if include_feature_stories:
        payload["feature_stories"] = story.generate_feature_stories(max_features=top_n)
    return payload


def generate_json_report(
    story: Any,
    output_path: str,
    *,
    top_n: int = 10,
    include_summary: bool = True,
    include_feature_stories: bool = True,
) -> str:
    """Write :func:`story_to_dict` to ``output_path`` and return that path."""
    payload = story_to_dict(
        story,
        top_n=top_n,
        include_summary=include_summary,
        include_feature_stories=include_feature_stories,
    )
    text = json.dumps(payload, indent=2, ensure_ascii=False)
    path = Path(output_path)
    path.write_text(text + "\n", encoding="utf-8")
    return str(path)
