"""Metric direction and weighted composite ranking.

Re-exported from ``workflowset`` so ``from py_workflowsets.workflowset import
_is_lower_better`` stays valid.
"""

from typing import Dict, List

import pandas as pd

# Back-compat alias (re-imported by ``workflowset``); derived from the shared table.
from py_yardstick.directions import BUILTIN_METRIC_DIRECTIONS as _BUILTIN_DIRECTIONS

_MINIMIZE_METRICS = frozenset(n for n, d in _BUILTIN_DIRECTIONS.items() if d == "minimize")


def _is_lower_better(metric_name: str) -> bool:
    """Return True if lower values of this metric are better.

    Delegates to ``py_yardstick.directions.resolve_metric_direction`` so
    py_tune, py_workflowsets and py_backtest agree.
    """
    from py_yardstick.directions import resolve_metric_direction

    # user code -> public method -> _is_lower_better -> resolve_metric_direction
    return resolve_metric_direction(metric_name, stacklevel=4) == "minimize"


def _weighted_rank(
    metrics_df: pd.DataFrame,
    metric_weights: Dict[str, float],
    id_cols: List[str],
    value_col: str = "mean",
    metric_col: str = "metric",
) -> pd.DataFrame:
    """
    Compute weighted composite ranking from multiple metrics.

    Args:
        metrics_df: Long-format DataFrame with at least id_cols + [metric_col, value_col].
        metric_weights: Mapping of metric name -> weight (auto-normalized to sum to 1).
        id_cols: Columns that identify a workflow/model (e.g. ["wflow_id", "preprocessor", "model"]).
        value_col: Column containing metric values.
        metric_col: Column containing metric names.

    Returns:
        DataFrame with id_cols + [composite_score, rank], sorted by composite_score descending.
    """
    # Normalize weights to sum to 1.0
    total_weight = sum(metric_weights.values())
    if total_weight <= 0:
        raise ValueError("Metric weights must sum to a positive number")
    norm_weights = {k: v / total_weight for k, v in metric_weights.items()}

    # Pivot: one row per workflow, one column per metric value
    available = [m for m in norm_weights if m in metrics_df[metric_col].values]
    if not available:
        raise ValueError(
            f"None of the requested metrics {list(metric_weights.keys())} "
            f"found in results. Available: {list(metrics_df[metric_col].unique())}"
        )

    subset = metrics_df[metrics_df[metric_col].isin(available)]
    pivot = subset.pivot_table(index=id_cols, columns=metric_col, values=value_col)

    # Min-max normalize each metric to [0, 1]
    # For lower-is-better metrics, invert so that 1 = best (lowest)
    for m in available:
        if m not in pivot.columns:
            continue
        col = pivot[m]
        mn, mx = col.min(), col.max()
        if mx - mn == 0:
            pivot[m] = 0.5  # all same value
        elif _is_lower_better(m):
            pivot[m] = (mx - col) / (mx - mn)  # invert: low -> 1, high -> 0
        else:
            pivot[m] = (col - mn) / (mx - mn)  # high -> 1, low -> 0

    # Weighted composite score
    composite = pd.Series(0.0, index=pivot.index)
    for m in available:
        if m in pivot.columns:
            composite += norm_weights[m] * pivot[m].fillna(0)

    result = composite.reset_index()
    result.columns = list(id_cols) + ["composite_score"]
    result = result.sort_values("composite_score", ascending=False).reset_index(drop=True)
    result.insert(0, "rank", range(1, len(result) + 1))
    return result
