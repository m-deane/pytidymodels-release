"""
Cross-column mathematical aggregation features.

Computes row-wise aggregations (sum, mean, prod, min, max, std, median, range)
across groups of numeric columns.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Any
import pandas as pd
import numpy as np
from ..selectors import resolve_selector

# Built-in aggregation functions (row-wise, NaN-aware)
_AGG_FUNCTIONS = {
    "sum": lambda arr: np.nansum(arr, axis=1),
    "mean": lambda arr: np.nanmean(arr, axis=1),
    "prod": lambda arr: np.nanprod(arr, axis=1),
    "min": lambda arr: np.nanmin(arr, axis=1),
    "max": lambda arr: np.nanmax(arr, axis=1),
    "std": lambda arr: np.nanstd(arr, axis=1, ddof=1),
    "median": lambda arr: np.nanmedian(arr, axis=1),
    "range": lambda arr: np.nanmax(arr, axis=1) - np.nanmin(arr, axis=1),
}

# Propagating versions (NaN propagates through)
_AGG_FUNCTIONS_PROPAGATE = {
    "sum": lambda arr: np.sum(arr, axis=1),
    "mean": lambda arr: np.mean(arr, axis=1),
    "prod": lambda arr: np.prod(arr, axis=1),
    "min": lambda arr: np.min(arr, axis=1),
    "max": lambda arr: np.max(arr, axis=1),
    "std": lambda arr: np.std(arr, axis=1, ddof=1),
    "median": lambda arr: np.median(arr, axis=1),
    "range": lambda arr: np.max(arr, axis=1) - np.min(arr, axis=1),
}


@dataclass
class StepMathFeatures:
    """Create aggregated features across groups of numeric columns.

    For each specified function, computes the row-wise aggregation across the
    specified columns and adds it as a new column.

    Parameters
    ----------
    columns : list of str or selector
        Columns to aggregate across (e.g., ['price', 'quantity', 'discount'])
    functions : list of str or callable
        Aggregation functions: 'sum', 'mean', 'prod', 'min', 'max', 'std',
        'median', 'range'. Also supports callables that take a 2D array and
        return a 1D array (row-wise aggregation).
    drop_original : bool, default=False
        Whether to drop the original columns after creating aggregated features
    prefix : str, optional
        Prefix for new column names. Default uses function name.
        If prefix is given, columns are named '{prefix}_{func}'.
        Otherwise they are named '{col1}_{col2}_..._{func}'.
    missing_values : str, default='ignore'
        How to handle NaN: 'ignore' (use nanmean etc.), 'raise', 'propagate'
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step
    """

    columns: Union[str, List[str], Callable]
    functions: List[Union[str, Callable]]
    drop_original: bool = False
    prefix: Optional[str] = None
    missing_values: str = "ignore"
    skip: bool = False
    id: Optional[str] = None

    # Prepared state (stored after prep)
    _resolved_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if self.missing_values not in ("ignore", "raise", "propagate"):
            raise ValueError(
                f"missing_values must be 'ignore', 'raise', or 'propagate', "
                f"got '{self.missing_values}'"
            )

        if not self.functions:
            raise ValueError("functions must be a non-empty list")

        # Validate string function names
        for fn in self.functions:
            if isinstance(fn, str) and fn not in _AGG_FUNCTIONS:
                raise ValueError(
                    f"Unknown aggregation function '{fn}'. "
                    f"Choose from: {sorted(_AGG_FUNCTIONS.keys())} "
                    f"or pass a callable."
                )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Resolve column selectors and validate columns.

        Parameters
        ----------
        data : DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        self
            Prepared step with resolved column names
        """
        if self.skip:
            return self
        # L-R2: StepMathFeatures is stateless (just column resolution), so
        # prep(training=False) can safely run the same resolution logic.
        # Previously the unprepared return caused bake() to raise.

        # Resolve columns
        if isinstance(self.columns, str):
            resolved = [self.columns]
        elif callable(self.columns):
            resolved = resolve_selector(self.columns, data)
        else:
            resolved = list(self.columns)

        # Validate all columns exist
        missing = [c for c in resolved if c not in data.columns]
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")

        # Validate all columns are numeric
        non_numeric = [c for c in resolved if not pd.api.types.is_numeric_dtype(data[c])]
        if non_numeric:
            raise ValueError(f"Non-numeric columns cannot be aggregated: {non_numeric}")

        if len(resolved) == 0:
            raise ValueError("No columns resolved for aggregation")

        prepared = replace(self)
        prepared._resolved_columns = resolved
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply row-wise aggregations to data.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Data with new aggregated columns appended
        """
        if self.skip:
            return data.copy()
        if not self._is_prepared:
            raise ValueError("StepMathFeatures must be prep()'d before bake()")

        result = data.copy()

        # Get the columns that actually exist in this data
        cols = [c for c in self._resolved_columns if c in result.columns]
        if len(cols) == 0:
            return result

        arr = result[cols].values.astype(float)

        # Check for NaN if raise mode
        if self.missing_values == "raise" and np.any(np.isnan(arr)):
            raise ValueError(
                "Missing values found in aggregation columns and " "missing_values='raise'"
            )

        # Build column name prefix
        if self.prefix is not None:
            name_prefix = self.prefix
        else:
            name_prefix = "_".join(cols)

        # Select function lookup based on missing_values strategy
        if self.missing_values == "propagate":
            fn_lookup = _AGG_FUNCTIONS_PROPAGATE
        else:
            fn_lookup = _AGG_FUNCTIONS

        for fn in self.functions:
            if isinstance(fn, str):
                col_name = f"{name_prefix}_{fn}"
                result[col_name] = fn_lookup[fn](arr)
            elif callable(fn):
                fn_name = getattr(fn, "__name__", "custom")
                col_name = f"{name_prefix}_{fn_name}"
                result[col_name] = fn(arr)
            else:
                raise TypeError(f"Each function must be a string or callable, got {type(fn)}")

        # Drop originals if requested
        if self.drop_original:
            result = result.drop(columns=[c for c in cols if c in result.columns])

        return result
