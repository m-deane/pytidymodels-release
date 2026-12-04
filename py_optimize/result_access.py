"""Readers for an :class:`~py_optimize.result.OptimizeResult`.

``to_dict`` stays on the key set its tests lock. ``result_summary`` is that
payload plus ``baseline_inputs``. ``to_frame`` is ``tidy()`` plus ``delta``.
``decision_note`` is one paragraph a report can paste beside a model story.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd

from py_optimize.result import OptimizeResult, python_scalar


def to_frame(result: OptimizeResult) -> pd.DataFrame:
    """Baseline, recommended value and delta, one row per decision variable.

    ``delta`` is ``recommended - baseline`` when both are numeric, and missing
    when the baseline was not stored.
    """
    frame = result.tidy().copy()
    frame["delta"] = pd.to_numeric(frame["recommended"], errors="coerce") - pd.to_numeric(
        frame["baseline"], errors="coerce"
    )
    return frame


def result_summary(result: OptimizeResult) -> Dict[str, Any]:
    """``to_dict()`` plus ``baseline_inputs``.

    Nested baselines stay nested dicts. Numpy scalars become plain Python
    numbers so the payload JSON-encodes.
    """
    payload = result.to_dict()
    payload["baseline_inputs"] = _plain(result.baseline_inputs)
    return payload


def decision_note(result: OptimizeResult) -> str:
    """One paragraph: the solver, the score, and each decision's move."""
    frame = to_frame(result)
    glance = result.glance().iloc[0]
    sentences = [f"The search used {glance['method']} and scored {glance['predicted']}."]
    has_group = "group" in frame.columns
    moves = []
    for row in frame.itertuples(index=False):
        label = f"{row.group} / {row.variable}" if has_group else str(row.variable)
        moves.append(f"{label} moves from {row.baseline} to {row.recommended} (delta {row.delta})")
    if moves:
        sentences.append("; ".join(moves) + ".")
    return " ".join(sentences)


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if value is None:
        return None
    return python_scalar(value)
