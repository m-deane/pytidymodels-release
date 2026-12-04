"""Library-contract helpers for the Model Health Check dashboard.

Metric names follow ``py_yardstick`` (``r_squared``). Coefficient frames accept
the sklearn layout (``variable`` / ``coefficient``) and the PyMC layout
(``term`` / ``estimate``).
"""

from typing import Any, Iterable, List, Optional, Sequence

import pandas as pd

# Legacy dashboard keys that mean the yardstick metric name.
_METRIC_ALIASES = {
    "rsq": "r_squared",
    "r2": "r_squared",
}


def canonical_metric_name(metric_name: str) -> str:
    """Return the yardstick metric name for a dashboard metric key."""
    if not isinstance(metric_name, str):
        return metric_name
    key = metric_name.strip().lower()
    return _METRIC_ALIASES.get(key, metric_name)


def metric_lookup_names(metric_name: str) -> List[str]:
    """Names to try when reading a metric from a frame column or long metric field."""
    canonical = canonical_metric_name(metric_name)
    names = [canonical]
    if isinstance(metric_name, str) and metric_name not in names:
        names.append(metric_name)
    for alias, target in _METRIC_ALIASES.items():
        if target == canonical and alias not in names:
            names.append(alias)
    return names


def dedupe_canonical_metrics(metric_names: Iterable[str]) -> List[str]:
    """Map aliases onto yardstick names and drop duplicates, preserving order."""
    seen = []
    for name in metric_names:
        key = canonical_metric_name(name)
        if key not in seen:
            seen.append(key)
    return seen


def normalize_metric_frame(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Rewrite a long metrics frame so ``metric`` uses yardstick names.

    ``rsq`` and ``r2`` become ``r_squared``. Frames without a ``metric`` column
    are returned unchanged.
    """
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return frame
    if "metric" not in frame.columns:
        return frame
    out = frame.copy()
    out["metric"] = out["metric"].map(
        lambda value: canonical_metric_name(value) if isinstance(value, str) else value
    )
    return out


def _coalesce_column(frame: pd.DataFrame, primary: str, alias: str) -> None:
    if alias not in frame.columns:
        return
    if primary not in frame.columns:
        frame[primary] = frame[alias]
        return
    missing = frame[primary].isna()
    if bool(missing.any()):
        frame.loc[missing, primary] = frame.loc[missing, alias]


def normalize_coefficient_frame(frame: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    """Accept sklearn and PyMC coefficient columns on one frame.

    Adds ``variable`` from ``term`` and ``coefficient`` from ``estimate`` when
    the sklearn names are missing or only partly filled. The original PyMC
    columns are kept.
    """
    if frame is None or not isinstance(frame, pd.DataFrame) or frame.empty:
        return frame
    out = frame.copy()
    _coalesce_column(out, "variable", "term")
    _coalesce_column(out, "coefficient", "estimate")
    return out


def first_present_column(columns: Sequence[Any], candidates: Sequence[str]) -> Optional[str]:
    """Return the first candidate that is an actual column name."""
    present = set(columns)
    for name in candidates:
        if name in present:
            return name
    return None
