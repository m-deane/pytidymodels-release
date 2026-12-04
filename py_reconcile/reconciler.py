"""
Main reconciliation API.

Provides the reconcile() function that takes base forecasts and a hierarchy
specification, applies a reconciliation method, and returns coherent forecasts.
"""

from typing import List, Optional, Union

import numpy as np
import pandas as pd

from .hierarchy import HierarchySpec
from .methods import BottomUp, MinTrace, OptimalCombination, TopDown
from .results import ReconciliationResults

# Type alias for reconciliation methods
ReconciliationMethod = Union[BottomUp, TopDown, MinTrace, OptimalCombination]


_METHOD_NAMES = {
    "bottom_up": lambda: BottomUp(),
    "top_down": lambda: TopDown(),
    "top_down_average_proportions": lambda: TopDown("average_proportions"),
    "average_proportions": lambda: TopDown("average_proportions"),
    "top_down_proportions_of_averages": lambda: TopDown("proportions_of_averages"),
    "proportions_of_averages": lambda: TopDown("proportions_of_averages"),
    "min_trace": lambda: MinTrace("ols"),
    "ols": lambda: MinTrace("ols"),
    "wls": lambda: MinTrace("wls"),
    "mint_cov": lambda: MinTrace("mint_cov"),
    "mint_shrink": lambda: MinTrace("mint_shrink"),
    "optimal_combination": lambda: OptimalCombination(),
}


def _resolve_method(method):
    """Turn a documented method name (e.g. ``"bottom_up"``) into a method object."""
    if isinstance(method, str):
        key = method.strip().lower().replace("-", "_")
        if key not in _METHOD_NAMES:
            raise ValueError(
                f"Unknown reconciliation method '{method}'. Pass a method object "
                f"(BottomUp(), MinTrace('ols'), ...) or one of: {sorted(_METHOD_NAMES)}"
            )
        return _METHOD_NAMES[key]()
    return method


def reconcile(
    base_forecasts: pd.DataFrame,
    hierarchy: HierarchySpec,
    method: Union[ReconciliationMethod, List[ReconciliationMethod]],
    residuals: Optional[pd.DataFrame] = None,
) -> Union[ReconciliationResults, List[ReconciliationResults]]:
    """Reconcile base forecasts to be coherent with the hierarchy.

    Applies one or more reconciliation methods to transform base forecasts
    so that they satisfy the aggregation constraints defined by the hierarchy
    (i.e., children sum to parents at every level).

    Args:
        base_forecasts: DataFrame with columns for each series in the
                        hierarchy. Column names must match hierarchy.names.
        hierarchy: HierarchySpec defining the hierarchical structure.
        method: A reconciliation method (or list for comparison).
        residuals: Optional DataFrame of in-sample residuals for methods
                   that need them (WLS, MinT). Columns match hierarchy.names.

    Returns:
        ReconciliationResults if a single method is given, or a list of
        ReconciliationResults if multiple methods are given.

    Raises:
        ValueError: If base_forecasts columns don't match hierarchy names,
                    or if required residuals are missing.

    Examples:
        >>> from py_reconcile import reconcile, HierarchySpec, BottomUp, MinTrace
        >>> spec = HierarchySpec.from_groups(data, levels=["region", "store"])
        >>> result = reconcile(base_forecasts, spec, BottomUp())
        >>> # Compare multiple methods
        >>> results = reconcile(base_forecasts, spec, [BottomUp(), MinTrace("ols")])
    """
    if isinstance(method, list):
        return [
            _reconcile_single(base_forecasts, hierarchy, _resolve_method(m), residuals)
            for m in method
        ]
    return _reconcile_single(base_forecasts, hierarchy, _resolve_method(method), residuals)


def _reconcile_single(
    base_forecasts: pd.DataFrame,
    hierarchy: HierarchySpec,
    method: ReconciliationMethod,
    residuals: Optional[pd.DataFrame],
) -> ReconciliationResults:
    """Apply a single reconciliation method.

    Args:
        base_forecasts: DataFrame with forecast columns.
        hierarchy: HierarchySpec.
        method: A single reconciliation method.
        residuals: Optional residuals DataFrame.

    Returns:
        ReconciliationResults.
    """
    # Validate that forecast columns contain all hierarchy series
    missing = [n for n in hierarchy.names if n not in base_forecasts.columns]
    if missing:
        raise ValueError(
            f"base_forecasts is missing columns for series: {missing[:5]}"
            + (f" ... and {len(missing) - 5} more" if len(missing) > 5 else "")
        )

    # Extract forecast values as (n_series, n_time) array
    y_hat = np.array([base_forecasts[name].values for name in hierarchy.names])  # (n_total, n_time)

    # Extract residuals if provided
    res_array = None
    if residuals is not None:
        res_missing = [n for n in hierarchy.names if n not in residuals.columns]
        if res_missing:
            raise ValueError(f"residuals is missing columns for series: {res_missing[:5]}")
        res_array = np.array([residuals[name].values for name in hierarchy.names])

    # Apply reconciliation
    if y_hat.shape[1] == 1:
        # Single time step: use 1D path
        y_reconciled = method.reconcile(y_hat[:, 0], hierarchy.S, residuals=res_array)
        if y_reconciled.ndim == 1:
            y_reconciled = y_reconciled[:, np.newaxis]
    else:
        y_reconciled = method.reconcile(y_hat, hierarchy.S, residuals=res_array)

    # Build output DataFrame
    reconciled_df = pd.DataFrame(
        {name: y_reconciled[i] for i, name in enumerate(hierarchy.names)},
        index=base_forecasts.index,
    )

    return ReconciliationResults(
        forecasts=reconciled_df,
        method=method.name,
        hierarchy=hierarchy,
        base_forecasts=base_forecasts,
    )
