"""Per-resample weights for tuning metric aggregation.

``add_resample_weights`` follows ``tune::add_resample_weights``. Weights are
checked, normalized to sum to 1, and stored on the rset. Equal weights are
stored as ``None`` (R's NULL).

Aggregation follows ``estimate_tune_results``: weights are joined to resample
ids and used only when a summary is computed (``show_best``, ``select_best``,
``select_by_one_std_err``, ``select_by_pct_loss``). Per-fold metric rows are
left unchanged. The weighted mean is ``stats::weighted.mean`` (``na.rm`` is
FALSE). The standard error is ``cov.wt``'s unbiased standard deviation divided
by ``sqrt(effective_n)``, with ``effective_n = (sum w)^2 / sum(w^2)``.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence
import warnings

import numpy as np
import pandas as pd

WEIGHTS_ATTR = ".resample_weights"

_NON_RSET = (str, bytes, pd.DataFrame, pd.Series)


def add_resample_weights(rset: Any, weights: Sequence[float]) -> Any:
    """Attach per-resample weights used when summarized tuning metrics are computed.

    Args:
        rset: An rsample object (``vfold_cv``, ``time_series_cv``, or another
            object with a ``splits`` sequence).
        weights: One non-negative weight per resample. Normalized to sum to 1.
            Weights that are equal after normalization are stored as ``None``.

    Returns:
        The same rset, with ``.resample_weights`` set.

    Raises:
        TypeError: ``rset`` is not a resampling object, or ``weights`` is not
            numeric.
        ValueError: The length, sign, or total of ``weights`` is invalid.
    """
    n_resamples = _require_rset(rset)
    normalized = _validate_resample_weights(weights, n_resamples)
    return _attach(rset, normalized)


def calculate_resample_weights(rset: Any) -> List[float]:
    """Weights proportional to each resample's analysis-set size.

    Larger analysis sets get a larger share. The result sums to 1. Pass it to
    :func:`add_resample_weights` to use it during metric aggregation. Equal
    sizes stay equal here; :func:`add_resample_weights` then stores no weights.

    Args:
        rset: An rsample object.

    Returns:
        A list of floats, one per resample, summing to 1.
    """
    _require_rset(rset)
    sizes = []
    for split in _splits_of(rset):
        analysis = split.analysis() if hasattr(split, "analysis") else split.training()
        sizes.append(int(len(analysis)))
    total = sum(sizes)
    if total <= 0:
        raise ValueError("resamples have no analysis rows to weight.")
    return [size / total for size in sizes]


def extract_resample_weights(x: Any) -> Optional[List[float]]:
    """Return resample weights from an rset or from tuning results.

    Args:
        x: An rset passed through :func:`add_resample_weights`, or tuning
            results whose ``resamples`` carry those weights.

    Returns:
        The normalized weights, or ``None`` when the object is unweighted
        (including the equal-weight case).

    Raises:
        TypeError: ``x`` is neither an rset nor tuning results.
    """
    if _is_rset(x):
        direct = getattr(x, WEIGHTS_ATTR, None)
        if direct is None:
            return None
        return [float(value) for value in direct]

    resamples = getattr(x, "resamples", None)
    has_metrics = getattr(x, "metrics", None) is not None
    if resamples is None and not has_metrics:
        raise TypeError("x must be an rset or tune results object.")

    direct = getattr(x, WEIGHTS_ATTR, None)
    if direct is not None:
        return [float(value) for value in direct]
    if resamples is None:
        return None
    nested = getattr(resamples, WEIGHTS_ATTR, None)
    if nested is None:
        return None
    return [float(value) for value in nested]


def summarize_config_metrics(
    frame: pd.DataFrame,
    value_col: str,
    weights: Optional[Sequence[float]],
    *,
    label_frame: Optional[pd.DataFrame] = None,
    with_spread: bool = False,
) -> pd.DataFrame:
    """Per-``.config`` mean, and optionally std, n, and sem.

    With ``weights is None`` this is pandas' unweighted ``groupby`` (sample
    standard deviation). With weights, the mean is ``weighted.mean`` and
    ``sem`` is the unbiased weighted standard deviation divided by
    ``sqrt(effective_n)``. A count mismatch ignores the weights.
    """
    if frame.empty or weights is None:
        return _unweighted_summary(frame, value_col, with_spread)

    source = frame if label_frame is None else label_frame
    lookup = _weight_lookup(source, weights)
    if lookup is None:
        return _unweighted_summary(frame, value_col, with_spread)
    if ".resample" not in frame.columns or frame[".resample"].map(lookup).isna().any():
        warnings.warn(
            "resample weights do not match .resample labels; "
            "this summary uses an unweighted mean.",
            UserWarning,
            stacklevel=3,
        )
        return _unweighted_summary(frame, value_col, with_spread)

    rows = []
    for config, group in frame.groupby(".config", sort=True):
        values = group[value_col].to_numpy(dtype=float)
        group_weights = group[".resample"].map(lookup).to_numpy(dtype=float)
        mean, std, n, sem = _weighted_stats(values, group_weights)
        row: Dict[str, Any] = {".config": config, "mean": mean}
        if with_spread:
            row["std"] = std
            row["n"] = n
            row["sem"] = sem
        rows.append(row)
    columns = [".config", "mean"]
    if with_spread:
        columns = [".config", "mean", "std", "n", "sem"]
    return pd.DataFrame(rows, columns=columns)


def _unweighted_summary(frame: pd.DataFrame, value_col: str, with_spread: bool) -> pd.DataFrame:
    if with_spread:
        return (
            frame.groupby(".config")[value_col].agg(mean="mean", std="std", n="count").reset_index()
        )
    summary = frame.groupby(".config")[value_col].mean().reset_index()
    summary.columns = [".config", "mean"]
    return summary


def _weight_lookup(frame: pd.DataFrame, weights: Sequence[float]) -> Optional[Dict[Any, float]]:
    """Map resample id → weight, or None when the weights must be ignored."""
    if ".resample" not in frame.columns:
        warnings.warn(
            "resample weights do not match .resample labels; "
            "this summary uses an unweighted mean.",
            UserWarning,
            stacklevel=4,
        )
        return None
    distinct = list(dict.fromkeys(frame[".resample"].tolist()))
    n_weights = len(list(weights))
    if len(distinct) != n_weights:
        warnings.warn(
            "Number of weights ({0}) does not match number of resamples ({1}). "
            "Weights will be ignored.".format(n_weights, len(distinct)),
            UserWarning,
            stacklevel=4,
        )
        return None
    resolved: List[int] = []
    for label in distinct:
        index = _fold_index(label)
        if index is None:
            resolved = []
            break
        resolved.append(index)
    if len(resolved) == n_weights and sorted(resolved) == list(range(n_weights)):
        return {label: float(weights[index]) for label, index in zip(distinct, resolved)}
    return {label: float(weights[pos]) for pos, label in enumerate(distinct)}


def _weighted_stats(values: np.ndarray, weights: np.ndarray):
    """Return ``(mean, std, n, sem)`` using tune's weighted summary."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = ~np.isnan(values)
    n = int(np.sum(valid))
    if (
        values.size == 0
        or np.any(np.isnan(values))
        or np.any(~np.isfinite(weights))
        or float(np.sum(weights)) <= 0
    ):
        return float("nan"), float("nan"), n, float("nan")
    mean = float(np.average(values, weights=weights))
    std = _weighted_sd(values, weights)
    ess = _effective_sample_size(weights[valid])
    if n <= 1 or not np.isfinite(std):
        sem = float("nan")
    else:
        sem = float(std / np.sqrt(max(ess, 1.0)))
    return mean, std, n, sem


def _weighted_sd(values: np.ndarray, weights: np.ndarray) -> float:
    """Unbiased weighted sd from ``stats::cov.wt`` (method ``"unbiased"``)."""
    valid = ~np.isnan(values)
    if int(np.sum(valid)) <= 1 or not np.all(valid):
        return float("nan")
    total = float(np.sum(weights))
    if total <= 0:
        return float("nan")
    normalized = weights / total
    center = float(np.sum(normalized * values))
    covariance = float(np.sum(normalized * (values - center) ** 2))
    denom = 1.0 - float(np.sum(normalized**2))
    if denom <= 0:
        return float("nan")
    return float(np.sqrt(covariance / denom))


def _effective_sample_size(weights: np.ndarray) -> float:
    weights = np.asarray(weights, dtype=float)
    weights = weights[~np.isnan(weights)]
    if weights.size == 0:
        return 0.0
    sum_sq = float(np.sum(weights**2))
    if sum_sq == 0:
        return 0.0
    return float((float(np.sum(weights)) ** 2) / sum_sq)


def _require_rset(rset: Any) -> int:
    if isinstance(rset, _NON_RSET) or not _is_rset(rset):
        raise TypeError("rset must be an rset object.")
    return len(_splits_of(rset))


def _is_rset(rset: Any) -> bool:
    if isinstance(rset, _NON_RSET):
        return False
    splits = getattr(rset, "splits", None)
    if not isinstance(splits, (list, tuple)):
        return False
    return all(_is_split(item) for item in splits)


def _is_split(obj: Any) -> bool:
    return hasattr(obj, "analysis") or hasattr(obj, "training")


def _splits_of(rset: Any) -> list:
    return list(getattr(rset, "splits"))


def _validate_resample_weights(weights: Sequence[float], n_resamples: int) -> Optional[List[float]]:
    if isinstance(weights, (str, bytes)):
        raise TypeError("weights must be numeric.")
    try:
        array = np.asarray(list(weights), dtype=float)
    except (TypeError, ValueError) as exc:
        raise TypeError("weights must be numeric.") from exc
    if array.ndim != 1:
        raise ValueError("weights must be a one-dimensional numeric vector.")
    if int(array.shape[0]) != n_resamples:
        raise ValueError(
            "Length of weights ({0}) must equal number of resamples ({1}).".format(
                int(array.shape[0]), n_resamples
            )
        )
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise ValueError("weights must be non-negative.")
    if not np.any(array > 0):
        raise ValueError("At least one weight must be positive.")
    normalized = array / array.sum()
    equal = np.full(n_resamples, 1.0 / n_resamples)
    if np.allclose(normalized, equal):
        return None
    return [float(value) for value in normalized]


def _attach(rset: Any, weights: Optional[List[float]]) -> Any:
    try:
        setattr(rset, WEIGHTS_ATTR, weights)
        return rset
    except (AttributeError, TypeError):
        pass
    try:
        object.__setattr__(rset, WEIGHTS_ATTR, weights)
    except (AttributeError, TypeError) as exc:
        raise TypeError("rset must be an rset object that can store resample weights.") from exc
    return rset


def _fold_index(label: Any) -> Optional[int]:
    if not isinstance(label, str) or not label.startswith("Fold"):
        return None
    suffix = label[4:]
    if not suffix.isdigit():
        return None
    return int(suffix) - 1
