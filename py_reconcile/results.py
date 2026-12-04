"""
ReconciliationResults: Container for reconciliation outputs.

Stores reconciled forecasts alongside the hierarchy specification
and method used, providing utilities for coherence verification
and metric evaluation at each hierarchy level.
"""

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np
import pandas as pd

from .hierarchy import HierarchySpec


@dataclass
class ReconciliationResults:
    """Results from hierarchical reconciliation.

    Attributes:
        forecasts: DataFrame with reconciled forecasts. Columns are
                   series names (matching hierarchy.names).
        method: Name of the reconciliation method used.
        hierarchy: HierarchySpec defining the hierarchy structure.
        base_forecasts: Original (unreconciled) forecasts DataFrame.
    """

    forecasts: pd.DataFrame
    method: str
    hierarchy: HierarchySpec
    base_forecasts: pd.DataFrame

    def coherence_check(self, tol: float = 1e-6) -> bool:
        """Verify that reconciled forecasts are coherent.

        Children must sum to parents at all levels within the tolerance.

        Args:
            tol: Numerical tolerance for coherence check.

        Returns:
            True if forecasts satisfy the hierarchy constraints.
        """
        return self.hierarchy.coherence_check(self.forecasts, tol=tol)

    def collect_metrics(
        self,
        truth: Optional[pd.DataFrame] = None,
        metrics: Optional[List[Callable]] = None,
    ) -> pd.DataFrame:
        """Evaluate reconciled forecasts per hierarchy level.

        Args:
            truth: DataFrame with actual values. Columns should match
                   the series names in self.hierarchy.names.
            metrics: List of metric functions. Each takes (actual, predicted)
                     and returns a scalar. If None, uses RMSE and MAE.

        Returns:
            DataFrame with columns: level, series, metric, value.

        Raises:
            ValueError: If truth is None.
        """
        if truth is None:
            raise ValueError("truth DataFrame is required for metric evaluation")

        if metrics is None:
            metrics = [_rmse, _mae]

        rows = []
        for level_name, series_names in self.hierarchy.level_map:
            for series_name in series_names:
                if series_name not in self.forecasts.columns:
                    continue
                if series_name not in truth.columns:
                    continue

                pred = self.forecasts[series_name].values
                actual = truth[series_name].values

                # Align lengths
                min_len = min(len(pred), len(actual))
                pred = pred[:min_len]
                actual = actual[:min_len]

                for metric_fn in metrics:
                    value = metric_fn(actual, pred)
                    rows.append(
                        {
                            "level": level_name,
                            "series": series_name,
                            "metric": metric_fn.__name__,
                            "value": value,
                        }
                    )

        return pd.DataFrame(rows)

    def level_summary(
        self,
        truth: Optional[pd.DataFrame] = None,
        metrics: Optional[List[Callable]] = None,
    ) -> pd.DataFrame:
        """Summarize metrics by hierarchy level.

        Args:
            truth: DataFrame with actual values.
            metrics: Metric functions (defaults to RMSE, MAE).

        Returns:
            DataFrame with average metrics per level.
        """
        detail = self.collect_metrics(truth=truth, metrics=metrics)
        if detail.empty:
            return detail
        return (
            detail.groupby(["level", "metric"])["value"]
            .mean()
            .reset_index()
            .rename(columns={"value": "mean_value"})
        )


def _rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error."""
    return float(np.sqrt(np.mean((actual - predicted) ** 2)))


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error."""
    return float(np.mean(np.abs(actual - predicted)))
