"""
HierarchySpec: Specification of hierarchical time series structure.

The summing matrix S maps bottom-level series to all series in the hierarchy:
    y_all = S @ y_bottom

This module handles building the hierarchy from group columns or explicit
matrices, and provides utilities for checking forecast coherence.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class HierarchySpec:
    """Specification of a hierarchical time series structure.

    The summing matrix S maps bottom-level series to all series:
        y_all = S @ y_bottom

    Attributes:
        S: Summing matrix of shape (n_total, n_bottom).
        names: Series names at all levels, ordered top-to-bottom.
        bottom_names: Bottom-level series names.
        levels: Level names (e.g., ("total", "region", "store")).
        level_map: Mapping from level name to list of series names at that level.
    """

    S: np.ndarray
    names: Tuple[str, ...]
    bottom_names: Tuple[str, ...]
    levels: Tuple[str, ...]
    level_map: Tuple[Tuple[str, Tuple[str, ...]], ...]

    def __post_init__(self) -> None:
        """Validate the bottom-up ordering contract of the summing matrix.

        M-F2 fix: ``BottomUp.reconcile`` (and other methods) assume that the
        bottom-level series are the LAST ``n_bottom`` rows of ``S`` (i.e. the
        final ``n_bottom`` rows form the n_bottom x n_bottom identity block).
        This is a hidden contract; validate it here so that malformed matrices
        fail fast instead of producing silently-wrong reconciliations.
        """
        S_arr = np.asarray(self.S, dtype=float)
        if S_arr.ndim != 2:
            raise ValueError(f"HierarchySpec.S must be 2D, got ndim={S_arr.ndim}")
        n_total, n_bottom = S_arr.shape
        if n_total < n_bottom:
            raise ValueError(
                f"HierarchySpec.S has fewer rows ({n_total}) than columns "
                f"({n_bottom}); expected n_total >= n_bottom."
            )
        bottom_block = S_arr[n_total - n_bottom :, :]
        if not np.allclose(bottom_block, np.eye(n_bottom)):
            raise ValueError(
                "HierarchySpec requires bottom-up ordering: the last "
                f"n_bottom ({n_bottom}) rows of S must form the identity "
                "block (i.e. upper-level rows first, bottom-level rows last). "
                "Reorder `names` and `S` so that the identity block appears "
                "at the bottom."
            )

    @classmethod
    def from_groups(
        cls,
        data: pd.DataFrame,
        levels: List[str],
        total_name: str = "Total",
    ) -> "HierarchySpec":
        """Build hierarchy from group columns in a DataFrame.

        Creates a hierarchical structure where each level aggregates the
        levels below it. The top level is the total (sum of everything).

        Args:
            data: DataFrame containing the group columns.
            levels: List of column names defining the hierarchy from top
                    to bottom (e.g., ["region", "store"]).
            total_name: Name for the top-level total series.

        Returns:
            HierarchySpec with the summing matrix and metadata.

        Raises:
            ValueError: If levels are not found in data or hierarchy is invalid.

        Examples:
            >>> data = pd.DataFrame({
            ...     "region": ["East", "East", "West"],
            ...     "store": ["S1", "S2", "S3"],
            ...     "sales": [100, 200, 150]
            ... })
            >>> spec = HierarchySpec.from_groups(data, levels=["region", "store"])
        """
        for level in levels:
            if level not in data.columns:
                raise ValueError(f"Level column '{level}' not found in data")

        # Get unique bottom-level combinations
        bottom_df = data[levels].drop_duplicates().sort_values(levels).reset_index(drop=True)
        n_bottom = len(bottom_df)

        if n_bottom == 0:
            raise ValueError("No bottom-level series found in data")

        # Build bottom-level names (concatenate all level values)
        bottom_names_list = []
        for _, row in bottom_df.iterrows():
            name = "/".join(str(row[lev]) for lev in levels)
            bottom_names_list.append(name)

        # Build all series names and the S matrix rows
        all_names = []
        s_rows = []
        level_map_dict: Dict[str, List[str]] = {}

        # Level 0: Total (sum of all bottom series)
        all_names.append(total_name)
        s_rows.append(np.ones(n_bottom))
        level_map_dict["total"] = [total_name]

        # Intermediate levels: each unique value at level k aggregates
        # the bottom series that match on levels 0..k
        for depth in range(len(levels) - 1):
            agg_levels = levels[: depth + 1]
            level_name = levels[depth]
            groups = bottom_df[agg_levels].drop_duplicates().sort_values(agg_levels)
            group_names = []

            for _, group_row in groups.iterrows():
                name = "/".join(str(group_row[lev]) for lev in agg_levels)
                group_names.append(name)
                all_names.append(name)

                # Build the S row: 1 where bottom series matches this group.
                # NaN != NaN under `==`, so a plain equality mask would zero
                # out every bottom row for a NaN-valued group (including the
                # rows that produced that NaN group); match NaN-to-NaN via
                # isna() instead.
                mask = np.ones(n_bottom, dtype=float)
                for lev in agg_levels:
                    target = group_row[lev]
                    if pd.isna(target):
                        col_match = bottom_df[lev].isna()
                    else:
                        col_match = bottom_df[lev] == target
                    mask *= col_match.values.astype(float)
                s_rows.append(mask)

            level_map_dict[level_name] = group_names

        # Bottom level: identity rows
        bottom_level_name = levels[-1]
        level_map_dict[bottom_level_name] = list(bottom_names_list)
        for i in range(n_bottom):
            all_names.append(bottom_names_list[i])
            row = np.zeros(n_bottom)
            row[i] = 1.0
            s_rows.append(row)

        S = np.vstack(s_rows)
        all_level_names = ("total",) + tuple(levels)

        level_map_tuple = tuple((k, tuple(v)) for k, v in level_map_dict.items())

        return cls(
            S=S,
            names=tuple(all_names),
            bottom_names=tuple(bottom_names_list),
            levels=all_level_names,
            level_map=level_map_tuple,
        )

    @classmethod
    def from_matrix(
        cls,
        S: np.ndarray,
        names: List[str],
        bottom_names: List[str],
        levels: List[str],
        level_map: Optional[Dict[str, List[str]]] = None,
    ) -> "HierarchySpec":
        """Build from an explicit summing matrix.

        Args:
            S: Summing matrix of shape (n_total, n_bottom).
            names: Names for all series (rows of S).
            bottom_names: Names for bottom-level series (columns of S).
            levels: Level names.
            level_map: Optional mapping from level name to series names.

        Returns:
            HierarchySpec.

        Raises:
            ValueError: If dimensions are inconsistent.
        """
        S = np.asarray(S, dtype=float)
        if S.ndim != 2:
            raise ValueError(f"S must be 2D, got {S.ndim}D")
        if S.shape[0] != len(names):
            raise ValueError(f"S has {S.shape[0]} rows but {len(names)} names provided")
        if S.shape[1] != len(bottom_names):
            raise ValueError(
                f"S has {S.shape[1]} columns but {len(bottom_names)} " f"bottom_names provided"
            )

        if level_map is None:
            level_map_tuple = tuple(
                (levels[0], tuple(names[:1])),
                # Cannot infer intermediate levels without more info
            )
            # Fallback: put all names under a single level
            level_map_tuple = (("all", tuple(names)),)
        else:
            level_map_tuple = tuple((k, tuple(v)) for k, v in level_map.items())

        return cls(
            S=S,
            names=tuple(names),
            bottom_names=tuple(bottom_names),
            levels=tuple(levels),
            level_map=level_map_tuple,
        )

    def get_level_names(self, level: str) -> Tuple[str, ...]:
        """Get series names at a specific hierarchy level.

        Args:
            level: Level name (e.g., "total", "region", "store").

        Returns:
            Tuple of series names at that level.

        Raises:
            ValueError: If level is not found.
        """
        for lev_name, lev_series in self.level_map:
            if lev_name == level:
                return lev_series
        raise ValueError(
            f"Level '{level}' not found. Available levels: " f"{[lev for lev, _ in self.level_map]}"
        )

    @property
    def n_total(self) -> int:
        """Total number of series at all levels."""
        return self.S.shape[0]

    @property
    def n_bottom(self) -> int:
        """Number of bottom-level series."""
        return self.S.shape[1]

    def coherence_check(
        self,
        forecasts: Union[np.ndarray, pd.Series, pd.DataFrame],
        tol: float = 1e-6,
    ) -> bool:
        """Verify that forecasts are coherent (children sum to parents).

        Coherent forecasts satisfy: y = S @ y_bottom, where y_bottom are
        the bottom-level entries of y.

        Args:
            forecasts: Forecast values for all series. If DataFrame, columns
                       should match self.names.
            tol: Tolerance for numerical comparison.

        Returns:
            True if forecasts are coherent within tolerance.
        """
        if isinstance(forecasts, pd.DataFrame):
            # Extract values in the order of self.names
            y = np.array([forecasts[name].values for name in self.names])
            # y is (n_series, n_time), check column-wise
            y_bottom = y[self.n_total - self.n_bottom :, :]
            y_reconstructed = self.S @ y_bottom
            return bool(np.allclose(y, y_reconstructed, atol=tol))
        elif isinstance(forecasts, pd.Series):
            y = forecasts.values
        else:
            y = np.asarray(forecasts)

        if y.ndim == 1:
            if len(y) != self.n_total:
                raise ValueError(f"Expected {self.n_total} values, got {len(y)}")
            y_bottom = y[self.n_total - self.n_bottom :]
            y_reconstructed = self.S @ y_bottom
            return bool(np.allclose(y, y_reconstructed, atol=tol))
        else:
            # 2D: (n_series, n_time)
            y_bottom = y[self.n_total - self.n_bottom :, :]
            y_reconstructed = self.S @ y_bottom
            return bool(np.allclose(y, y_reconstructed, atol=tol))
