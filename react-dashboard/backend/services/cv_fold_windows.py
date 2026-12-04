"""Which rows each cross-validation fold was scored on.

The per-fold metric rows the executor saves carry a fold label ("Fold01") and
nothing else, so a reader cannot place a fold in time. This reads, from the
resamples the run was scored on, each fold's assessment row count and, when
the fold is one block of time, its first and last date.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

import pandas as pd

logger = logging.getLogger(__name__)


def _iso(value: Any) -> str:
    return pd.Timestamp(value).isoformat()


def cv_fold_windows(resamples: Any, date_column: Optional[str]) -> Dict[str, Dict[str, Any]]:
    """``{"Fold01": {"assess_n": 12, "assess_start": ..., "assess_end": ...}}``.

    Folds are labelled by position, the way py_tune labels them
    (``Fold{k:02d}``, k from 1). The dates are given only when the assessment
    rows are one block of time: no training row of the fold is dated strictly
    between its first and last assessment date. A shuffled k-fold therefore
    gets a row count and no dates, because its "range" would span the whole
    series and say nothing. Returns ``{}`` when the resamples cannot be read.
    """
    windows: Dict[str, Dict[str, Any]] = {}
    try:
        splits = list(resamples)
    except TypeError:
        return windows
    for position, split in enumerate(splits, start=1):
        try:
            assessment = split.testing()
            window: Dict[str, Any] = {"assess_n": int(len(assessment))}
            if date_column and date_column in assessment.columns and len(assessment) > 0:
                dates = pd.to_datetime(assessment[date_column], errors="coerce").dropna()
                if len(dates) == len(assessment):
                    start, end = dates.min(), dates.max()
                    training = split.training()
                    train_dates = pd.to_datetime(training[date_column], errors="coerce").dropna()
                    inside = ((train_dates > start) & (train_dates < end)).any()
                    if not bool(inside):
                        window["assess_start"] = _iso(start)
                        window["assess_end"] = _iso(end)
            windows[f"Fold{position:02d}"] = window
        except Exception as exc:  # noqa: BLE001 - a fold without a window keeps its label
            logger.debug("No assessment window for fold %d: %s", position, exc)
    return windows
