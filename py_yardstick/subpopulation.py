"""
Subpopulation analysis for model evaluation.

Provides tools for evaluating model performance across data subgroups,
temporal slices, and numeric bins. Includes an assertion framework for
defining minimum performance thresholds per subgroup.
"""

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from .metrics import metric_set


def _call_metric_set(combined, truth, pred, train=None):
    """Call ``combined(truth, pred)`` threading ``train`` when supported.

    metric_set results and individual scale-free metrics (mase/rmsse) accept a
    ``train`` keyword carrying the in-sample training-outcome series; plain
    metrics (rmse, mae, ...) do not. We only pass ``train`` when the callable can
    accept it so a mixed metric set never raises ``TypeError``.
    """
    if train is not None:
        import inspect

        try:
            sig = inspect.signature(combined)
            accepts_train = "train" in sig.parameters or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            accepts_train = False
        if accepts_train:
            return combined(truth, pred, train=train)
    return combined(truth, pred)


# ============================================================================
# Group Evaluation
# ============================================================================


def group_evaluate(
    data: pd.DataFrame,
    truth_col: str,
    pred_col: str,
    group_col: Union[str, List[str]],
    metrics: Union[Callable, List[Callable]],
    train_col: Optional[str] = None,
) -> pd.DataFrame:
    """
    Evaluate model performance across subgroups defined by one or more columns.

    Splits data by group_col values and computes the specified metrics for each
    group. Supports single or multiple group columns (cross-tabulation).

    Args:
        data: DataFrame containing truth, predictions, and group columns.
        truth_col: Name of the column with actual values.
        pred_col: Name of the column with predicted values.
        group_col: Column name(s) defining the groups. Can be a single string
            or a list of strings for cross-tabulation.
        metrics: A metric function, a list of metric functions, or a
            metric_set callable (from py_yardstick.metric_set).
        train_col: Optional name of a column holding the in-sample
            training-outcome series for each row. When supplied, the per-group
            values of this column are threaded into the metric set as ``train=``
            so scale-free time series metrics (mase/rmsse) can compute their
            naive scaling factor. When omitted and the metric set contains a
            train-requiring metric, that metric is skipped-with-warning by the
            metric set rather than crashing the evaluation.

    Returns:
        DataFrame with columns: group, metric, value, n_obs.
        When multiple group columns are used, the ``group`` column contains
        a tuple string representation of the group key.

    Examples:
        >>> import pandas as pd
        >>> from py_yardstick import rmse, mae, metric_set
        >>> data = pd.DataFrame({
        ...     "truth": [1, 2, 3, 4, 5, 6],
        ...     "pred": [1.1, 2.2, 2.9, 4.1, 4.8, 6.2],
        ...     "region": ["A", "A", "A", "B", "B", "B"],
        ... })
        >>> group_evaluate(data, "truth", "pred", "region", metric_set(rmse, mae))
    """
    if truth_col not in data.columns:
        raise ValueError(f"truth_col '{truth_col}' not found in data")
    if pred_col not in data.columns:
        raise ValueError(f"pred_col '{pred_col}' not found in data")
    if train_col is not None and train_col not in data.columns:
        raise ValueError(f"train_col '{train_col}' not found in data")

    # Normalise group_col to list
    if isinstance(group_col, str):
        group_cols = [group_col]
    else:
        group_cols = list(group_col)

    for col in group_cols:
        if col not in data.columns:
            raise ValueError(f"group_col '{col}' not found in data")

    # Build the combined metric callable
    if isinstance(metrics, list):
        combined = metric_set(*metrics)
    elif hasattr(metrics, "metrics"):
        # Already a metric_set
        combined = metrics
    else:
        # Single metric function
        combined = metric_set(metrics)

    results = []
    grouped = data.groupby(group_cols, sort=True)

    for group_key, group_df in grouped:
        # Format group label: unwrap single-element tuples
        if len(group_cols) == 1:
            if isinstance(group_key, tuple):
                label = str(group_key[0])
            else:
                label = str(group_key)
        else:
            label = str(group_key)

        truth = group_df[truth_col]
        pred = group_df[pred_col]
        n_obs = len(group_df)

        # Thread the per-group training-outcome series so scale-free TS metrics
        # (mase/rmsse) can compute their naive scaling factor. Only pass ``train``
        # when one is in scope (train_col supplied); the metric set skips-with-
        # warning rather than crashing when a train-requiring metric has none.
        train = group_df[train_col] if train_col is not None else None
        metric_results = _call_metric_set(combined, truth, pred, train=train)
        metric_results = metric_results.copy()
        metric_results["group"] = label
        metric_results["n_obs"] = n_obs
        results.append(metric_results)

    if not results:
        return pd.DataFrame(columns=["group", "metric", "value", "n_obs"])

    result = pd.concat(results, ignore_index=True)
    return result[["group", "metric", "value", "n_obs"]]


# ============================================================================
# Temporal Slicing
# ============================================================================


def slice_by_time(
    data: pd.DataFrame,
    date_col: str,
    period: str = "month",
) -> List[Tuple[str, pd.DataFrame]]:
    """
    Slice data into temporal bins for use with group_evaluate.

    Args:
        data: DataFrame containing a datetime column.
        date_col: Name of the datetime column.
        period: Temporal grouping period. One of "day", "week", "month",
            "quarter", "year".

    Returns:
        List of (label, DataFrame) tuples sorted chronologically.

    Examples:
        >>> import pandas as pd
        >>> data = pd.DataFrame({
        ...     "date": pd.date_range("2023-01-01", periods=90, freq="D"),
        ...     "y": range(90),
        ... })
        >>> slices = slice_by_time(data, "date", period="month")
        >>> len(slices)
        3
    """
    if date_col not in data.columns:
        raise ValueError(f"date_col '{date_col}' not found in data")

    dt_series = pd.to_datetime(data[date_col])

    valid_periods = {"day", "week", "month", "quarter", "year"}
    if period not in valid_periods:
        raise ValueError(f"period must be one of {valid_periods}, got '{period}'")

    if period == "day":
        labels = dt_series.dt.strftime("%Y-%m-%d")
    elif period == "week":
        # ISO week: YYYY-Www
        labels = dt_series.dt.strftime("%G-W%V")
    elif period == "month":
        labels = dt_series.dt.strftime("%Y-%m")
    elif period == "quarter":
        labels = dt_series.dt.year.astype(str) + "-Q" + dt_series.dt.quarter.astype(str)
    elif period == "year":
        labels = dt_series.dt.strftime("%Y")

    temp = data.copy()
    temp["__slice_label__"] = labels.values

    slices = []
    for label in temp["__slice_label__"].unique():
        mask = temp["__slice_label__"] == label
        group_df = temp.loc[mask].drop(columns=["__slice_label__"]).copy()
        slices.append((label, group_df))

    # Sort by first date in each slice
    slices.sort(key=lambda x: pd.to_datetime(data.loc[x[1].index, date_col]).min())
    return slices


# ============================================================================
# Numeric Slicing
# ============================================================================


def slice_by_numeric(
    data: pd.DataFrame,
    col: str,
    n_bins: int = 5,
    method: str = "quantile",
    breaks: Optional[Sequence[float]] = None,
) -> List[Tuple[str, pd.DataFrame]]:
    """
    Bin a numeric column into groups for use with group_evaluate.

    Args:
        data: DataFrame containing the numeric column.
        col: Name of the numeric column to bin.
        n_bins: Number of bins (default 5). Ignored when method="custom".
        method: Binning method. One of "quantile" (equal count),
            "equal_width", "custom" (requires breaks param).
        breaks: Explicit bin edges for method="custom". Must be a sorted
            sequence of at least 2 values.

    Returns:
        List of (label, DataFrame) tuples sorted by bin order.

    Examples:
        >>> import pandas as pd
        >>> data = pd.DataFrame({"x": range(100), "y": range(100)})
        >>> slices = slice_by_numeric(data, "x", n_bins=4, method="quantile")
        >>> len(slices)
        4
    """
    if col not in data.columns:
        raise ValueError(f"col '{col}' not found in data")

    valid_methods = {"quantile", "equal_width", "custom"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}, got '{method}'")

    series = data[col].astype(float)

    # Handle degenerate case: all values identical (or single unique after NaN removal)
    unique_vals = series.dropna().unique()
    if len(unique_vals) <= 1 and method != "custom":
        val_str = str(unique_vals[0]) if len(unique_vals) == 1 else "nan"
        label = f"[{val_str}]"
        return [(label, data.copy())]

    if method == "quantile":
        bin_labels = pd.qcut(series, q=n_bins, duplicates="drop")
        if bin_labels.isna().all():
            # qcut produced all NaN (e.g. too few distinct values)
            bin_labels = pd.cut(series, bins=min(n_bins, len(unique_vals)), duplicates="drop")
    elif method == "equal_width":
        bin_labels = pd.cut(series, bins=n_bins, duplicates="drop")
    elif method == "custom":
        if breaks is None:
            raise ValueError("breaks parameter is required for method='custom'")
        breaks_list = list(breaks)
        if len(breaks_list) < 2:
            raise ValueError("breaks must have at least 2 values")
        bin_labels = pd.cut(series, bins=breaks_list, duplicates="drop")

    temp = data.copy()
    temp["__bin_label__"] = bin_labels

    # Drop rows where binning produced NaN (outside custom breaks)
    temp = temp.dropna(subset=["__bin_label__"])

    slices = []
    for label in temp["__bin_label__"].cat.categories:
        mask = temp["__bin_label__"] == label
        group_df = temp.loc[mask].drop(columns=["__bin_label__"]).copy()
        if len(group_df) > 0:
            slices.append((str(label), group_df))

    return slices


# ============================================================================
# Assertion Set
# ============================================================================


class AssertionSet:
    """
    Define and check minimum performance thresholds per subgroup.

    Useful for fairness monitoring, SLA compliance, and automated quality gates.

    Examples:
        >>> assertions = AssertionSet()
        >>> assertions.add_assertion("A", "rmse", 1.0, direction="lte")
        >>> assertions.add_assertion("B", "rmse", 1.0, direction="lte")
        >>> # Check against evaluation results from group_evaluate()
        >>> results = assertions.check(eval_df)
    """

    def __init__(self):
        self._assertions: List[Dict] = []

    def add_assertion(
        self,
        group_name: str,
        metric: str,
        threshold: float,
        direction: str = "gte",
    ) -> "AssertionSet":
        """
        Add a performance assertion for a subgroup.

        Args:
            group_name: The group value to check (must match group_evaluate output).
            metric: Metric name (e.g., "rmse", "r_squared").
            threshold: Threshold value.
            direction: Comparison direction. One of:
                - "gte": actual >= threshold (e.g., R-squared must be >= 0.8)
                - "lte": actual <= threshold (e.g., RMSE must be <= 1.0)
                - "gt": actual > threshold
                - "lt": actual < threshold
                - "eq": actual == threshold

        Returns:
            self (for method chaining).
        """
        valid_directions = {"gte", "lte", "gt", "lt", "eq"}
        if direction not in valid_directions:
            raise ValueError(f"direction must be one of {valid_directions}, got '{direction}'")

        self._assertions.append(
            {
                "group": str(group_name),
                "metric": metric,
                "threshold": threshold,
                "direction": direction,
            }
        )
        return self

    def check(self, evaluation_results: pd.DataFrame) -> List[Dict]:
        """
        Check assertions against evaluation results from group_evaluate().

        Args:
            evaluation_results: DataFrame with columns: group, metric, value, n_obs
                (as returned by group_evaluate).

        Returns:
            List of dicts, each with keys: group, metric, threshold, direction,
            actual, passed.
        """
        if evaluation_results.empty:
            return [
                {
                    "group": a["group"],
                    "metric": a["metric"],
                    "threshold": a["threshold"],
                    "direction": a["direction"],
                    "actual": np.nan,
                    "passed": False,
                }
                for a in self._assertions
            ]

        results = []
        for assertion in self._assertions:
            mask = (evaluation_results["group"] == assertion["group"]) & (
                evaluation_results["metric"] == assertion["metric"]
            )
            matched = evaluation_results.loc[mask, "value"]

            if len(matched) == 0:
                actual = np.nan
                passed = False
            else:
                actual = float(matched.iloc[0])
                passed = self._compare(actual, assertion["threshold"], assertion["direction"])

            results.append(
                {
                    "group": assertion["group"],
                    "metric": assertion["metric"],
                    "threshold": assertion["threshold"],
                    "direction": assertion["direction"],
                    "actual": actual,
                    "passed": passed,
                }
            )

        return results

    def summary(self, evaluation_results: pd.DataFrame) -> pd.DataFrame:
        """
        Return a summary DataFrame of assertion results.

        Args:
            evaluation_results: DataFrame from group_evaluate().

        Returns:
            DataFrame with columns: group, metric, threshold, direction, actual, passed.
        """
        check_results = self.check(evaluation_results)
        if not check_results:
            return pd.DataFrame(
                columns=["group", "metric", "threshold", "direction", "actual", "passed"]
            )
        return pd.DataFrame(check_results)

    @staticmethod
    def _compare(actual: float, threshold: float, direction: str) -> bool:
        """Perform the comparison, returning False for NaN actual."""
        if np.isnan(actual):
            return False
        if direction == "gte":
            return actual >= threshold
        elif direction == "lte":
            return actual <= threshold
        elif direction == "gt":
            return actual > threshold
        elif direction == "lt":
            return actual < threshold
        elif direction == "eq":
            return actual == threshold
        return False

    def __len__(self) -> int:
        return len(self._assertions)

    def __repr__(self) -> str:
        return f"AssertionSet(n_assertions={len(self._assertions)})"
