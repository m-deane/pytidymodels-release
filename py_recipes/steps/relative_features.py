"""
Ratio and difference features relative to a reference column.

Computes ratio, difference, or percentage change of selected columns
relative to a reference column.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable
import pandas as pd
import numpy as np
from ..selectors import resolve_selector

_VALID_FUNCTIONS = {"ratio", "difference", "pct_diff"}


@dataclass
class StepRelativeFeatures:
    """Create features relative to a reference column.

    Computes ratio, difference, or percentage change of selected columns
    relative to a reference column.

    Parameters
    ----------
    columns : list of str or selector
        Columns to transform
    reference : str
        Reference column name
    functions : list of str
        Operations: 'ratio' (col/ref), 'difference' (col-ref),
        'pct_diff' ((col-ref)/ref)
    drop_original : bool, default=False
        Whether to drop original columns
    fill_value : float, optional
        Value to use when reference is zero (for ratio/pct_diff).
        Default np.nan.
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step
    """

    columns: Union[str, List[str], Callable]
    reference: str
    functions: List[str]
    drop_original: bool = False
    fill_value: float = np.nan
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _resolved_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if not self.functions:
            raise ValueError("functions must be a non-empty list")

        invalid = [f for f in self.functions if f not in _VALID_FUNCTIONS]
        if invalid:
            raise ValueError(
                f"Unknown function(s): {invalid}. " f"Choose from: {sorted(_VALID_FUNCTIONS)}"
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
            Prepared step
        """
        if self.skip:
            return self
        # L-R2: StepRelativeFeatures is stateless (just column validation
        # and resolution), so prep(training=False) can safely run the same
        # logic. Previously the unprepared return caused bake() to raise.

        # Validate reference column
        if self.reference not in data.columns:
            raise ValueError(f"Reference column '{self.reference}' not found in data")
        if not pd.api.types.is_numeric_dtype(data[self.reference]):
            raise ValueError(f"Reference column '{self.reference}' must be numeric")

        # Resolve columns
        if isinstance(self.columns, str):
            resolved = [self.columns]
        elif callable(self.columns):
            resolved = resolve_selector(self.columns, data)
        else:
            resolved = list(self.columns)

        # Remove reference column from list if present
        resolved = [c for c in resolved if c != self.reference]

        # Validate existence and numeric type
        missing = [c for c in resolved if c not in data.columns]
        if missing:
            raise ValueError(f"Columns not found in data: {missing}")

        non_numeric = [c for c in resolved if not pd.api.types.is_numeric_dtype(data[c])]
        if non_numeric:
            raise ValueError(f"Non-numeric columns: {non_numeric}")

        if len(resolved) == 0:
            raise ValueError("No columns resolved for relative feature creation")

        prepared = replace(self)
        prepared._resolved_columns = resolved
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Compute relative features.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Data with new relative feature columns appended
        """
        if self.skip:
            return data.copy()
        if not self._is_prepared:
            raise ValueError("StepRelativeFeatures must be prep()'d before bake()")

        result = data.copy()

        if self.reference not in result.columns:
            return result

        ref_values = result[self.reference].values.astype(float)
        # Mask where reference is zero (for division operations)
        ref_is_zero = ref_values == 0

        cols = [c for c in self._resolved_columns if c in result.columns]
        if len(cols) == 0:
            return result

        for col in cols:
            col_values = result[col].values.astype(float)

            for func in self.functions:
                if func == "ratio":
                    new_col = f"{col}_ratio_{self.reference}"
                    values = np.where(
                        ref_is_zero,
                        self.fill_value,
                        col_values / np.where(ref_is_zero, 1.0, ref_values),
                    )
                    result[new_col] = values

                elif func == "difference":
                    new_col = f"{col}_diff_{self.reference}"
                    result[new_col] = col_values - ref_values

                elif func == "pct_diff":
                    new_col = f"{col}_pctdiff_{self.reference}"
                    values = np.where(
                        ref_is_zero,
                        self.fill_value,
                        (col_values - ref_values) / np.where(ref_is_zero, 1.0, ref_values),
                    )
                    result[new_col] = values

        # Drop originals if requested
        if self.drop_original:
            result = result.drop(columns=[c for c in cols if c in result.columns])

        return result
