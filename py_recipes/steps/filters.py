"""
Feature filtering preprocessing steps

Provides zero variance, near-zero variance, linear combination, and missing data filters.
"""

from dataclasses import dataclass
from typing import List, Union, Callable
import pandas as pd
import numpy as np

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)


@dataclass
class StepZv:
    """
    Remove zero variance columns.

    Removes columns that have the same value for all observations,
    as they provide no predictive information.

    Attributes:
        columns: Columns to check (selector function, column names, or None for all numeric)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepZv":
        """
        Identify zero variance columns.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepZv with columns to remove
        """
        # Use resolve_selector to handle callable selectors
        cols = resolve_step_columns(self.columns, data)

        # Find columns with zero variance
        cols_to_remove = []
        for col in cols:
            if data[col].nunique() <= 1:
                cols_to_remove.append(col)

        return PreparedStepZv(columns_to_remove=cols_to_remove)


@dataclass
class PreparedStepZv:
    """
    Fitted zero variance filter.

    Attributes:
        columns_to_remove: Columns identified as zero variance
    """

    columns_to_remove: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Remove zero variance columns.

        Args:
            data: Data to transform

        Returns:
            DataFrame with zero variance columns removed
        """
        result = data.copy()

        # Remove columns that exist in the data
        cols_to_drop = [col for col in self.columns_to_remove if col in result.columns]
        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)

        return result


@dataclass
class StepNzv:
    """
    Remove near-zero variance columns.

    Removes columns with very low variance based on:
    - Frequency ratio: ratio of most common to second most common value
    - Unique value percentage: percentage of unique values

    Attributes:
        columns: Columns to check (selector function, column names, or None for all numeric)
        freq_cut: Frequency ratio threshold (default: 95/5)
        unique_cut: Unique value percentage threshold (default: 10%)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    freq_cut: float = 19.0  # 95/5 ratio
    unique_cut: float = 10.0  # 10% unique values

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepNzv":
        """
        Identify near-zero variance columns.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepNzv with columns to remove
        """
        # Use resolve_selector to handle callable selectors
        cols = resolve_step_columns(self.columns, data)

        cols_to_remove = []
        n_rows = len(data)

        for col in cols:
            value_counts = data[col].value_counts()

            if len(value_counts) == 0:
                cols_to_remove.append(col)
                continue

            # Calculate frequency ratio
            if len(value_counts) > 1:
                freq_ratio = value_counts.iloc[0] / value_counts.iloc[1]
            else:
                freq_ratio = float("inf")

            # Calculate unique value percentage
            unique_pct = (len(value_counts) / n_rows) * 100

            # Remove if both conditions met
            if freq_ratio > self.freq_cut and unique_pct < self.unique_cut:
                cols_to_remove.append(col)

        return PreparedStepNzv(columns_to_remove=cols_to_remove)


@dataclass
class PreparedStepNzv:
    """
    Fitted near-zero variance filter.

    Attributes:
        columns_to_remove: Columns identified as near-zero variance
    """

    columns_to_remove: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Remove near-zero variance columns.

        Args:
            data: Data to transform

        Returns:
            DataFrame with near-zero variance columns removed
        """
        result = data.copy()

        cols_to_drop = [col for col in self.columns_to_remove if col in result.columns]
        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)

        return result


@dataclass
class StepLinComb:
    """
    Remove columns that are linear combinations of others.

    Identifies and removes columns that can be perfectly predicted
    from other columns, eliminating multicollinearity.

    Attributes:
        columns: Columns to check (selector function, column names, or None for all numeric)
        threshold: Tolerance for linear dependency detection (default: 1e-5)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    threshold: float = 1e-5

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepLinComb":
        """
        Identify linearly dependent columns.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepLinComb with columns to remove
        """
        # Use resolve_selector to handle callable selectors
        cols = resolve_step_columns(self.columns, data)

        if len(cols) == 0:
            return PreparedStepLinComb(columns_to_remove=[])

        # Get numeric data, dropping rows with any NaN — replacing NaN with 0
        # silently changes the linear structure of the matrix (zeros are real
        # observations, not missingness). Drop incomplete rows for the QR analysis.
        X_df = data[cols]
        complete_mask = ~X_df.isna().any(axis=1)
        n_dropped = int((~complete_mask).sum())
        if n_dropped > 0:
            import warnings

            n_total = len(X_df)
            warnings.warn(
                f"step_lincomb: dropped {n_dropped}/{n_total} rows with NaN "
                f"before linear-dependence analysis. If most rows are dropped, "
                f"consider step_naomit/step_impute_* before this step.",
                UserWarning,
                stacklevel=2,
            )
        X = X_df[complete_mask].values

        # If too few complete rows remain, skip safely (no removals)
        if X.shape[0] < max(2, X.shape[1]):
            return PreparedStepLinComb(columns_to_remove=[])

        cols_to_remove = []

        # Use QR decomposition to find linear dependencies
        try:
            _, R = np.linalg.qr(X)

            # Check diagonal of R matrix
            diag = np.abs(np.diag(R))

            # Columns with near-zero diagonal are linearly dependent
            for i, val in enumerate(diag):
                if val < self.threshold and i < len(cols):
                    cols_to_remove.append(cols[i])
        except np.linalg.LinAlgError:
            # If QR fails, try correlation-based approach
            corr_matrix = np.corrcoef(X.T)

            for i in range(len(cols)):
                for j in range(i + 1, len(cols)):
                    if abs(corr_matrix[i, j]) > (1.0 - self.threshold):
                        if cols[j] not in cols_to_remove:
                            cols_to_remove.append(cols[j])

        return PreparedStepLinComb(columns_to_remove=cols_to_remove)


@dataclass
class PreparedStepLinComb:
    """
    Fitted linear combination filter.

    Attributes:
        columns_to_remove: Columns identified as linear combinations
    """

    columns_to_remove: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Remove linearly dependent columns.

        Args:
            data: Data to transform

        Returns:
            DataFrame with linearly dependent columns removed
        """
        result = data.copy()

        cols_to_drop = [col for col in self.columns_to_remove if col in result.columns]
        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)

        return result


@dataclass
class StepFilterMissing:
    """
    Remove columns with high proportion of missing values.

    Filters out columns where missing data exceeds a threshold,
    as they may not be useful for modeling.

    Attributes:
        columns: Columns to check (selector function, column names, or None for all columns)
        threshold: Maximum proportion of missing values (default: 0.5)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    threshold: float = 0.5

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepFilterMissing":
        """
        Identify columns with excessive missing values.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepFilterMissing with columns to remove
        """
        # Use resolve_selector to handle callable selectors. With omitted
        # columns, default to non-outcome columns only: this step DROPS
        # columns whose missing-fraction exceeds the threshold, and dropping
        # the outcome (e.g. a sparse target on a forecast horizon) would break
        # the fit / leak via reindexing. Numeric predictors come from
        # resolve_step_columns (outcome excluded, univariate fallback); the
        # remaining non-numeric, non-outcome columns are appended so
        # categorical predictors can still be filtered.
        if self.columns is None:
            outcome = getattr(data, "_recipe_outcome", None)
            numeric_predictors = list(resolve_step_columns(None, data))
            cols = numeric_predictors + [
                c
                for c in data.columns
                if c not in numeric_predictors
                and c != outcome
                and not pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            cols = resolve_selector(self.columns, data)

        cols_to_remove = []
        n_rows = len(data)

        for col in cols:
            missing_pct = data[col].isna().sum() / n_rows

            if missing_pct > self.threshold:
                cols_to_remove.append(col)

        return PreparedStepFilterMissing(columns_to_remove=cols_to_remove)


@dataclass
class PreparedStepFilterMissing:
    """
    Fitted missing data filter.

    Attributes:
        columns_to_remove: Columns with excessive missing values
    """

    columns_to_remove: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Remove columns with excessive missing values.

        Args:
            data: Data to transform

        Returns:
            DataFrame with high-missing columns removed
        """
        result = data.copy()

        cols_to_drop = [col for col in self.columns_to_remove if col in result.columns]
        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)

        return result
