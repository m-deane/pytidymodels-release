"""Shared helpers for mode ``"quantile regression"``.

Supported specs are ``quantile_reg`` (sklearn) and ``boost_tree`` with the
LightGBM, XGBoost, or CatBoost engine. Other engines raise from
``ModelSpec.fit`` and name this list.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

QUANTILE_MODE = "quantile regression"

_SUPPORTED = (
    ("quantile_reg", "sklearn"),
    ("boost_tree", "lightgbm"),
    ("boost_tree", "xgboost"),
    ("boost_tree", "catboost"),
)

_SUPPORTED_TEXT = (
    "quantile_reg(engine='sklearn'), "
    "boost_tree(engine='lightgbm'), "
    "boost_tree(engine='xgboost'), "
    "boost_tree(engine='catboost')"
)


def pred_q_column(level: float) -> str:
    """Column name for one quantile level (``0.1`` -> ``.pred_q0.1``)."""
    return ".pred_q{}".format(format(float(level), "g"))


def parse_quantile_levels(levels: Any) -> List[float]:
    """Return validated quantile levels in ``(0, 1)``."""
    if levels is None or levels == "":
        raise ValueError("quantile regression requires quantile_levels")
    if isinstance(levels, str):
        parts = [part.strip() for part in levels.split(",")]
        raw = [part for part in parts if part]
    elif isinstance(levels, (list, tuple)):
        raw = list(levels)
    else:
        raise ValueError(
            "quantile_levels must be a sequence of probabilities, got {!r}".format(levels)
        )
    if not raw:
        raise ValueError("quantile regression requires quantile_levels")
    parsed = []
    for level in raw:
        if isinstance(level, bool) or not isinstance(level, (int, float, str)):
            raise ValueError("quantile level must be a number, got {!r}".format(level))
        try:
            value = float(level)
        except (TypeError, ValueError) as exc:
            raise ValueError("quantile level must be a number, got {!r}".format(level)) from exc
        if not 0.0 < value < 1.0:
            raise ValueError("quantile level must be between 0 and 1, got {}".format(value))
        parsed.append(value)
    return parsed


def assert_quantile_mode_supported(model_type: str, engine: Optional[str]) -> None:
    """Raise when this model/engine cannot estimate a set of quantiles."""
    if (model_type, engine) in _SUPPORTED:
        return
    raise ValueError(
        "mode 'quantile regression' is not supported for {} engine {!r}. "
        "Supported engines: {}.".format(model_type, engine, _SUPPORTED_TEXT)
    )


def levels_for_mode(spec: Any) -> Optional[List[float]]:
    """Levels stored by ``set_mode``, or None when the spec is not in that mode."""
    if getattr(spec, "mode", None) != QUANTILE_MODE:
        return None
    return parse_quantile_levels(spec.args.get("quantile_levels"))


def quantile_mode_frame(predictions_by_level: Dict[float, Any]) -> pd.DataFrame:
    """One ``.pred_q<level>`` column per level, monotone across levels.

    ``.pred`` is the 0.5 column when that level was requested.
    """
    levels = sorted(float(level) for level in predictions_by_level)
    stacked = np.column_stack(
        [np.asarray(predictions_by_level[level], dtype=float).ravel() for level in levels]
    )
    if len(levels) >= 2:
        stacked = np.maximum.accumulate(stacked, axis=1)
    frame = pd.DataFrame(
        {pred_q_column(level): stacked[:, index] for index, level in enumerate(levels)}
    )
    for level in levels:
        if abs(level - 0.5) < 1e-12:
            frame.insert(0, ".pred", frame[pred_q_column(level)].to_numpy())
            break
    return frame
