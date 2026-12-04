"""
Step for normalizing numeric columns

Wraps sklearn StandardScaler and MinMaxScaler for centering and scaling.
"""

import copy
from dataclasses import dataclass
from typing import List, Union, Optional, Any, Callable
import numpy as np
import pandas as pd


@dataclass
class StepNormalize:
    """
    Normalize numeric columns using sklearn scalers.

    Centers and scales numeric features to have standard distribution
    (zscore) or to a fixed range (minmax).

    Attributes:
        columns: Columns to normalize. Can be:
            - None: defaults to all_numeric_predictors() selector (excludes the
              outcome column so the target is never standardized / leaked)
            - str: single column name
            - List[str]: list of column names
            - Callable: selector function (e.g., all_numeric(), starts_with('temp'))
        method: "zscore" (StandardScaler) or "minmax" (MinMaxScaler)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    method: str = "zscore"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepNormalize":
        """
        Fit scaler to training data.

        Note: Datetime columns are automatically excluded from normalization.
        Use step_date() or step_timeseries_signature() to extract time features instead.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepNormalize with fitted scaler
        """
        from py_recipes.selectors import (
            resolve_selector,
            resolve_step_columns,
            all_numeric_predictors,
        )

        # Default to all_numeric_predictors() (NOT all_numeric()): normalization
        # is a predictor-scaling transform and must never standardize the outcome
        # column. all_numeric_predictors() is context-aware and excludes the
        # outcome via the _recipe_outcome attribute that Recipe.prep() stamps on
        # `data`. Standardizing the target would leak it and corrupt the
        # out-of-sample evaluation (mean->0, std->1).
        #
        # allow_univariate_fallback=False: resolve_step_columns()'s univariate
        # auto-detection (falling back to all_numeric() when the predictors-style
        # selector resolves to zero columns) exists for autoregressive feature
        # steps (lag/rolling/...) where the outcome is the only available signal
        # to derive NEW features from. Normalization instead OVERWRITES the
        # resolved columns in place, so letting that fallback fire here would
        # standardize the outcome itself whenever a scale_sensitive model has zero
        # numeric predictors (e.g. only categorical predictors) -- silently
        # corrupting predictions back on the original scale. With the fallback
        # disabled, a zero-numeric-predictor problem correctly resolves to no
        # columns, so this step becomes a no-op instead of leaking the target.
        cols = resolve_step_columns(self.columns, data, allow_univariate_fallback=False)

        # Exclude datetime columns from normalization
        # Datetime columns should be processed by step_date() or similar instead
        datetime_cols = [c for c in data.columns if pd.api.types.is_datetime64_any_dtype(data[c])]
        cols = [c for c in cols if c not in datetime_cols]

        # Fit scaler
        if self.method == "zscore":
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
        elif self.method == "minmax":
            from sklearn.preprocessing import MinMaxScaler

            scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

        if len(cols) > 0:
            scaler.fit(data[cols])
        else:
            scaler = None

        return PreparedStepNormalize(columns=cols, scaler=scaler, method=self.method)


@dataclass
class PreparedStepNormalize:
    """
    Fitted normalization step.

    Attributes:
        columns: Columns to normalize
        scaler: Fitted sklearn scaler
        method: Normalization method used
    """

    columns: List[str]
    scaler: Optional[Any]
    method: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply fitted scaler to new data.

        Handles missing columns gracefully - only transforms columns that exist.
        This is important when chaining with feature selection steps that may
        remove columns.

        Args:
            data: Data to transform

        Returns:
            DataFrame with normalized columns
        """
        result = data.copy()

        if self.scaler is not None and len(self.columns) > 0:
            # Check which columns exist in new data
            existing_cols = [col for col in self.columns if col in result.columns]

            if len(existing_cols) > 0:
                # Find indices of existing columns in original fitted columns
                col_indices = [self.columns.index(col) for col in existing_cols]

                # Extract transformation parameters for existing columns only
                if self.method == "zscore":
                    # StandardScaler: (X - mean) / std
                    mean_values = self.scaler.mean_[col_indices]
                    scale_values = self.scaler.scale_[col_indices]

                    # Manually apply transformation
                    result = _apply_affine(data, result, existing_cols, mean_values, scale_values)

                elif self.method == "minmax":
                    # MinMaxScaler: (X - min) * scale + min_value
                    # where scale = 1 / (max - min)
                    data_min = self.scaler.data_min_[col_indices]
                    data_range = self.scaler.data_range_[col_indices].copy()

                    # A constant training column has data_range == 0. sklearn's
                    # own MinMaxScaler.transform() guards this internally
                    # (_handle_zeros_in_scale: zero range -> divide by 1); this
                    # manual re-implementation must do the same, or a constant
                    # column produces NaN/inf here (StepScale/StepRange guard
                    # the equivalent case for zscore/range scaling).
                    data_range[data_range == 0] = 1.0

                    # Manually apply transformation
                    result = _apply_affine(data, result, existing_cols, data_min, data_range)

        return result


def _apply_affine(
    data: pd.DataFrame,
    result: pd.DataFrame,
    cols: List[str],
    shift: np.ndarray,
    divisor: np.ndarray,
) -> pd.DataFrame:
    """Return ``result`` with ``cols`` replaced by ``(x - shift) / divisor``.

    When every column is a plain numpy number and the frame's names are unique,
    the arithmetic runs once on a 2-D array and the frame is rebuilt with one
    concat, in the original column order. Values, dtypes, index and ``attrs``
    are the same as the pandas assignment below, which still handles every other
    case (extension dtypes, duplicate names).
    """
    frame_cols = data.columns
    plain = frame_cols.is_unique and all(
        isinstance(dtype, np.dtype) and dtype.kind in "biuf" for dtype in data.dtypes.loc[cols]
    )
    if not plain:
        result[cols] = (result[cols] - shift) / divisor
        return result
    values = (data[cols].to_numpy(dtype=float) - shift) / divisor
    scaled = pd.DataFrame(values, columns=cols, index=data.index)
    out = pd.concat([data.drop(columns=cols), scaled], axis=1)[frame_cols]
    out.attrs = copy.deepcopy(data.attrs)
    return out
