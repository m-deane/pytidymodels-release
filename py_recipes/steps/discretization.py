"""
Discretization preprocessing steps

Provides binning and cutting of continuous variables into categories.
"""

from dataclasses import dataclass
from typing import List, Optional, Union, Callable
import warnings
import pandas as pd
import numpy as np

from py_recipes.selectors import (
    resolve_selector,
    resolve_step_columns,
    all_numeric,
    all_numeric_predictors,
)


@dataclass
class StepDiscretize:
    """
    Discretize numeric columns into bins.

    Converts continuous variables into categorical bins based on quantiles
    or equal-width intervals. Useful for capturing non-linear relationships
    in linear models.

    Attributes:
        columns: Column selector (None = all numeric, can be string, list, or selector function)
        num_breaks: Number of bins (default: 4)
        method: Binning method ('quantile' or 'width')
        labels: Custom bin labels (None = auto-generate)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    num_breaks: int = 4
    method: str = "quantile"
    labels: Optional[List[str]] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepDiscretize":
        """
        Calculate bin edges from training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepDiscretize with bin edges
        """
        # Resolve selector to column list
        cols = resolve_step_columns(self.columns, data)

        # Exclude datetime columns (cannot be discretized)
        cols = [c for c in cols if not pd.api.types.is_datetime64_any_dtype(data[c])]

        # Calculate bin edges for each column
        bin_edges = {}

        for col in cols:
            col_data = data[col].dropna()

            if col_data.nunique() <= 1:
                # Constant column (or empty after dropna): quantile/width
                # edges would all collide to one point, np.unique would
                # collapse that to a single edge, and pd.cut then has zero
                # bins to work with -- every value silently becomes NaN.
                # Build a single-bin interval that brackets the constant
                # value instead, mirroring how pandas itself pads a
                # zero-range `pd.cut(bins=int)` call.
                value = float(col_data.iloc[0]) if len(col_data) else 0.0
                margin = abs(value) * 0.001 if value != 0 else 0.001
                edges = np.array([value - margin, value + margin])
                warnings.warn(
                    f"step_discretize: column '{col}' has {col_data.nunique()} "
                    f"unique value(s) after dropping NaN -- assigning it to a "
                    f"single bin instead of the requested {self.num_breaks}.",
                    UserWarning,
                )
            elif self.method == "quantile":
                # Quantile-based bins
                quantiles = np.linspace(0, 1, self.num_breaks + 1)
                edges = np.quantile(col_data, quantiles)
                # Ensure unique edges
                edges = np.unique(edges)
            else:  # width
                # Equal-width bins
                edges = np.linspace(col_data.min(), col_data.max(), self.num_breaks + 1)
                # Ensure unique edges (constant column => min==max => all edges collide)
                edges = np.unique(edges)

            bin_edges[col] = edges

        # Generate labels if not provided
        if self.labels is None:
            labels = [f"bin_{i+1}" for i in range(self.num_breaks)]
        else:
            labels = self.labels

        return PreparedStepDiscretize(columns=cols, bin_edges=bin_edges, labels=labels)


@dataclass
class PreparedStepDiscretize:
    """
    Fitted discretization step.

    Attributes:
        columns: Columns to discretize
        bin_edges: Dict of column -> bin edge arrays
        labels: Labels for bins
    """

    columns: List[str]
    bin_edges: dict
    labels: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply discretization.

        Args:
            data: Data to transform

        Returns:
            DataFrame with discretized columns
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns and col in self.bin_edges:
                edges = self.bin_edges[col]

                # Cut into bins
                # Use fewer labels if we have fewer bins due to unique edges
                n_bins = len(edges) - 1
                labels = self.labels[:n_bins] if len(self.labels) >= n_bins else None

                # Clamp values to bin edges so OOB values get the nearest
                # edge bin instead of NaN
                clamped = result[col].clip(lower=edges[0], upper=edges[-1])

                result[col] = pd.cut(
                    clamped, bins=edges, labels=labels, include_lowest=True, duplicates="drop"
                )

        return result


@dataclass
class StepCut:
    """
    Cut numeric columns at specified thresholds.

    Bins continuous variables at user-specified breakpoints,
    providing fine control over bin boundaries.

    Attributes:
        columns: Columns to cut
        breaks: Dict of column -> list of breakpoints
        labels: Dict of column -> list of labels (None = auto-generate)
        include_lowest: Include lowest value in first bin (default: True)
    """

    columns: Union[str, List[str], Callable[[pd.DataFrame], List[str]]]
    breaks: dict
    labels: Optional[dict] = None
    include_lowest: bool = True

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepCut":
        """
        Prepare cutting step.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepCut ready to cut
        """
        # Resolve selector callables (ultrareview REC-SELECTOR). Named lists still
        # work; callables such as all_numeric_predictors() previously crashed with
        # TypeError: 'function' object is not iterable.
        cols = resolve_step_columns(self.columns, data)

        # Exclude datetime columns (cannot be discretized)
        cols = [c for c in cols if not pd.api.types.is_datetime64_any_dtype(data[c])]

        if not isinstance(self.breaks, dict):
            raise TypeError(
                "step_cut: breaks must be a dict mapping column name -> list of "
                f"breakpoints, got {type(self.breaks).__name__}"
            )
        missing = [c for c in cols if c not in self.breaks]
        if missing:
            warnings.warn(
                f"step_cut: no breaks given for columns {missing}; they are left uncut.",
                UserWarning,
                stacklevel=2,
            )

        # Validate breaks
        valid_breaks = {}
        valid_labels = {}

        for col in cols:
            if col in self.breaks:
                breaks = sorted(self.breaks[col])
                valid_breaks[col] = breaks

                # Generate or validate labels
                n_bins = len(breaks) - 1
                if self.labels and col in self.labels:
                    labels = self.labels[col]
                    if len(labels) != n_bins:
                        # Auto-generate if mismatch
                        labels = [f"bin_{i+1}" for i in range(n_bins)]
                else:
                    labels = [f"bin_{i+1}" for i in range(n_bins)]

                valid_labels[col] = labels

        return PreparedStepCut(
            columns=cols,
            breaks=valid_breaks,
            labels=valid_labels,
            include_lowest=self.include_lowest,
        )


@dataclass
class PreparedStepCut:
    """
    Fitted cutting step.

    Attributes:
        columns: Columns to cut
        breaks: Dict of breakpoints
        labels: Dict of labels
        include_lowest: Include lowest value
    """

    columns: List[str]
    breaks: dict
    labels: dict
    include_lowest: bool

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply cutting transformation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with cut columns
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns and col in self.breaks:
                breaks = self.breaks[col]
                labels = self.labels[col]

                result[col] = pd.cut(
                    result[col],
                    bins=breaks,
                    labels=labels,
                    include_lowest=self.include_lowest,
                    duplicates="drop",
                )

        return result


@dataclass
class StepPercentile:
    """
    Convert numeric columns to percentile ranks.

    Transforms continuous variables to their percentile ranks (0-100 scale),
    useful for normalizing distributions and creating rank-based features.

    Attributes:
        columns: Column selector (None = all numeric, can be string, list, or selector function)
        num_breaks: Number of percentile bins (default: 100 for 0-100 scale)
        as_integer: Return integer percentiles (default: True)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    num_breaks: int = 100
    as_integer: bool = True

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepPercentile":
        """
        Calculate percentile breakpoints from training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepPercentile with percentile breakpoints
        """
        # Resolve selector to column list
        cols = resolve_step_columns(self.columns, data)

        # Exclude datetime columns (cannot be converted to percentiles)
        cols = [c for c in cols if not pd.api.types.is_datetime64_any_dtype(data[c])]

        # Calculate percentile breakpoints for each column
        percentile_breaks = {}

        for col in cols:
            col_data = data[col].dropna()

            # Calculate percentile breakpoints
            percentiles = np.linspace(0, 100, self.num_breaks + 1)
            breaks = np.percentile(col_data, percentiles)

            # Ensure unique breaks
            breaks = np.unique(breaks)

            percentile_breaks[col] = breaks

        return PreparedStepPercentile(
            columns=cols,
            percentile_breaks=percentile_breaks,
            num_breaks=self.num_breaks,
            as_integer=self.as_integer,
        )


@dataclass
class PreparedStepPercentile:
    """
    Fitted percentile conversion step.

    Attributes:
        columns: Columns to convert
        percentile_breaks: Dict of column -> percentile breakpoints
        num_breaks: Number of percentile bins
        as_integer: Return integer percentiles
    """

    columns: List[str]
    percentile_breaks: dict
    num_breaks: int
    as_integer: bool

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Convert values to percentile ranks.

        Args:
            data: Data to transform

        Returns:
            DataFrame with percentile-transformed columns
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns and col in self.percentile_breaks:
                breaks = self.percentile_breaks[col]

                values = result[col].values
                nan_mask = pd.isna(values)  # capture NaN positions before searchsorted

                # Use searchsorted to find percentile rank
                # This gives us the bin index for each value
                ranks = np.searchsorted(breaks, values, side="right")

                # Convert to percentile (0-100 scale or 0-num_breaks scale)
                n_bins = len(breaks) - 1
                if n_bins > 0:
                    percentiles = (ranks / n_bins) * self.num_breaks
                else:
                    percentiles = np.zeros_like(ranks, dtype=float)

                # Handle values outside the range
                percentiles = np.clip(percentiles, 0, self.num_breaks).astype(float)
                percentiles[nan_mask] = np.nan  # restore NaN after clipping

                if self.as_integer and not nan_mask.any():
                    # int dtype can't hold NaN, so only cast to int when no NaN is present
                    result[col] = percentiles.astype(int)
                else:
                    result[col] = percentiles

        return result
