"""Bounded ``tidy()`` for a few fitted recipe steps.

Supported prepared steps:

* ``PreparedStepPCA`` — loadings (``PC{k}:{column}``)
* ``PreparedStepNormalize`` — per-column center and scale
* ``PreparedStepCenter`` — training means
* ``PreparedStepScale`` — training standard deviations

A tidy method on every ``Prepared*`` class is the larger follow-up and is
intentionally not implemented here. Anything else raises ``TypeError``.
"""

from typing import Any

import pandas as pd

_COLUMNS = ["term", "estimate", "std_error", "statistic", "p_value"]

_SUPPORTED = (
    "PreparedStepPCA",
    "PreparedStepNormalize",
    "PreparedStepCenter",
    "PreparedStepScale",
)


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=_COLUMNS)


def _rows(records):
    if not records:
        return _empty()
    frame = pd.DataFrame.from_records(records)
    for column in _COLUMNS:
        if column not in frame.columns:
            frame[column] = pd.NA
    return frame[_COLUMNS]


def tidy_step(prepared: Any) -> pd.DataFrame:
    """Return a broom-shaped table for a supported prepared recipe step."""
    name = type(prepared).__name__
    if name == "PreparedStepPCA":
        return _tidy_pca(prepared)
    if name == "PreparedStepNormalize":
        return _tidy_normalize(prepared)
    if name == "PreparedStepCenter":
        return _tidy_center(prepared)
    if name == "PreparedStepScale":
        return _tidy_scale(prepared)
    raise TypeError(
        "tidy_step() supports {0}. Got {1}. A tidy method on every prepared "
        "recipe step is out of scope.".format(", ".join(_SUPPORTED), name)
    )


def _tidy_pca(prepared) -> pd.DataFrame:
    pca = getattr(prepared, "pca", None)
    columns = list(getattr(prepared, "columns", []) or [])
    if pca is None or not columns or not hasattr(pca, "components_"):
        return _empty()
    components = pca.components_
    records = []
    n_comp = min(len(components), int(getattr(prepared, "num_comp", len(components)) or 0))
    for k in range(n_comp):
        for j, column in enumerate(columns):
            if j >= len(components[k]):
                break
            records.append(
                {
                    "term": "PC{0}:{1}".format(k + 1, column),
                    "estimate": float(components[k, j]),
                    "std_error": pd.NA,
                    "statistic": pd.NA,
                    "p_value": pd.NA,
                }
            )
    return _rows(records)


def _tidy_normalize(prepared) -> pd.DataFrame:
    scaler = getattr(prepared, "scaler", None)
    columns = list(getattr(prepared, "columns", []) or [])
    if scaler is None or not columns:
        return _empty()
    method = getattr(prepared, "method", "")
    records = []
    if method == "zscore" and hasattr(scaler, "mean_") and hasattr(scaler, "scale_"):
        for i, column in enumerate(columns):
            records.append(
                {
                    "term": "{0}:mean".format(column),
                    "estimate": float(scaler.mean_[i]),
                }
            )
            records.append(
                {
                    "term": "{0}:scale".format(column),
                    "estimate": float(scaler.scale_[i]),
                }
            )
    elif method == "minmax" and hasattr(scaler, "data_min_") and hasattr(scaler, "data_range_"):
        for i, column in enumerate(columns):
            records.append(
                {
                    "term": "{0}:min".format(column),
                    "estimate": float(scaler.data_min_[i]),
                }
            )
            records.append(
                {
                    "term": "{0}:range".format(column),
                    "estimate": float(scaler.data_range_[i]),
                }
            )
    return _rows(records)


def _tidy_center(prepared) -> pd.DataFrame:
    means = getattr(prepared, "means", None) or {}
    return _rows([{"term": column, "estimate": float(value)} for column, value in means.items()])


def _tidy_scale(prepared) -> pd.DataFrame:
    stds = getattr(prepared, "stds", None) or {}
    return _rows([{"term": column, "estimate": float(value)} for column, value in stds.items()])
