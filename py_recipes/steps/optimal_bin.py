"""
Supervised optimal binning with monotonicity constraints.

Finds optimal bin boundaries that maximize the predictive relationship
between each numeric predictor and the outcome.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Literal, Tuple
import pandas as pd
import numpy as np


@dataclass
class StepOptimalBin:
    """
    Supervised optimal binning with monotonicity constraints.

    Finds mathematically optimal bin boundaries that maximize the predictive
    relationship between each numeric predictor and the outcome, optionally
    enforcing monotonicity constraints.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable (supervised step)
    columns : list of str or selector, optional
        Numeric columns to bin. Default: all numeric predictors except outcome.
    max_n_bins : int, default=5
        Maximum number of bins per variable
    min_bin_size : float, default=0.05
        Minimum fraction of observations per bin (0-1)
    monotonic_trend : str, optional
        Monotonicity constraint: 'ascending', 'descending', 'auto',
        'auto_heuristic', 'peak', 'valley', None (no constraint).
        'auto' detects via Spearman correlation.
    strategy : str, default='cart'
        Binning strategy: 'cart' (decision tree), 'quantile' (equal frequency),
        'uniform' (equal width), 'mdlp' (minimum description length)
    output_type : str, default='bin_index'
        Output type: 'bin_index' (integer 0..K-1), 'woe' (weight of evidence),
        'bin_mean' (mean target per bin), 'boundaries' (one-hot per bin)
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_optimal_bin(
    ...     outcome='target',
    ...     columns=['age', 'income'],
    ...     max_n_bins=5,
    ...     monotonic_trend='auto'
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    max_n_bins: int = 5
    min_bin_size: float = 0.05
    monotonic_trend: Optional[
        Literal["ascending", "descending", "auto", "auto_heuristic", "peak", "valley"]
    ] = None
    strategy: Literal["cart", "quantile", "uniform", "mdlp"] = "cart"
    output_type: Literal["bin_index", "woe", "bin_mean", "boundaries"] = "bin_index"
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _bin_edges: Dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _bin_stats: Dict[str, List[Dict[str, float]]] = field(
        default_factory=dict, init=False, repr=False
    )
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if self.max_n_bins < 2:
            raise ValueError(f"max_n_bins must be >= 2, got {self.max_n_bins}")
        if not (0.0 < self.min_bin_size < 0.5):
            raise ValueError(f"min_bin_size must be in (0, 0.5), got {self.min_bin_size}")
        valid_strategies = ("cart", "quantile", "uniform", "mdlp")
        if self.strategy not in valid_strategies:
            raise ValueError(f"strategy must be one of {valid_strategies}, got '{self.strategy}'")
        valid_outputs = ("bin_index", "woe", "bin_mean", "boundaries")
        if self.output_type not in valid_outputs:
            raise ValueError(
                f"output_type must be one of {valid_outputs}, got '{self.output_type}'"
            )
        valid_trends = (None, "ascending", "descending", "auto", "auto_heuristic", "peak", "valley")
        if self.monotonic_trend not in valid_trends:
            raise ValueError(
                f"monotonic_trend must be one of {valid_trends}, " f"got '{self.monotonic_trend}'"
            )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare step by finding optimal bin boundaries.

        Parameters
        ----------
        data : DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        self
            Prepared step with bin edges stored
        """
        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data columns")

        y = data[self.outcome].values

        # Resolve columns
        from py_recipes.selectors import resolve_selector

        if self.columns is None:
            candidate_cols = [
                c
                for c in data.columns
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        elif isinstance(self.columns, str):
            candidate_cols = [self.columns]
        elif callable(self.columns):
            candidate_cols = resolve_selector(self.columns, data)
            candidate_cols = [
                c
                for c in candidate_cols
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            candidate_cols = [
                c
                for c in list(self.columns)
                if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]

        if len(candidate_cols) == 0:
            raise ValueError("No numeric columns found for optimal binning")

        bin_edges: Dict[str, np.ndarray] = {}
        bin_stats: Dict[str, List[Dict[str, float]]] = {}

        # Try to use optbinning if available
        _has_optbinning = False
        try:
            import optbinning

            _has_optbinning = True
        except ImportError:
            pass

        for col in candidate_cols:
            x = data[col].values

            if _has_optbinning and self.strategy in ("cart", "mdlp"):
                edges, stats = self._bin_with_optbinning(x, y, col, optbinning)
            else:
                edges, stats = self._bin_native(x, y, col)

            bin_edges[col] = edges
            bin_stats[col] = stats

        # Create prepared instance
        prepared = replace(self)
        prepared._bin_edges = bin_edges
        prepared._bin_stats = bin_stats
        prepared._selected_columns = candidate_cols
        prepared._is_prepared = True

        return prepared

    def _bin_with_optbinning(
        self, x: np.ndarray, y: np.ndarray, col_name: str, optbinning_mod
    ) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        """
        Find optimal bins using optbinning library.

        Parameters
        ----------
        x : array
            Predictor values
        y : array
            Outcome values
        col_name : str
            Column name
        optbinning_mod : module
            The optbinning module

        Returns
        -------
        edges : array
            Bin edge values
        stats : list of dict
            Per-bin statistics
        """
        from optbinning import ContinuousOptimalBinning

        monotonic = self.monotonic_trend
        if monotonic == "auto_heuristic":
            monotonic = "auto"

        binning = ContinuousOptimalBinning(
            name=col_name,
            max_n_bins=self.max_n_bins,
            min_bin_size=self.min_bin_size,
            monotonic_trend=monotonic,
        )

        # Remove NaN for fitting
        mask = ~(np.isnan(x) | np.isnan(y))
        binning.fit(x[mask], y[mask])

        # Extract splits
        splits = binning.splits
        if len(splits) == 0:
            # No splits found, use single bin
            edges = np.array([-np.inf, np.inf])
        else:
            edges = np.concatenate([[-np.inf], splits, [np.inf]])

        # Compute bin statistics
        stats = self._compute_bin_stats(x, y, edges)

        return edges, stats

    def _bin_native(
        self, x: np.ndarray, y: np.ndarray, col_name: str
    ) -> Tuple[np.ndarray, List[Dict[str, float]]]:
        """
        Find optimal bins using native implementation.

        Uses decision tree (CART), quantile, or uniform strategy.

        Parameters
        ----------
        x : array
            Predictor values
        y : array
            Outcome values
        col_name : str
            Column name

        Returns
        -------
        edges : array
            Bin edge values
        stats : list of dict
            Per-bin statistics
        """
        # Remove NaN
        mask = ~(np.isnan(x) | np.isnan(y))
        x_clean = x[mask]
        y_clean = y[mask]
        n = len(x_clean)

        if n < 2:
            return np.array([-np.inf, np.inf]), [{"mean": float(np.nanmean(y)), "count": n}]

        min_samples_leaf = max(2, int(n * self.min_bin_size))

        if self.strategy == "cart" or self.strategy == "mdlp":
            edges = self._cart_binning(x_clean, y_clean, min_samples_leaf)
        elif self.strategy == "quantile":
            edges = self._quantile_binning(x_clean, n)
        else:  # uniform
            edges = self._uniform_binning(x_clean)

        # Enforce monotonicity if requested
        if self.monotonic_trend is not None:
            edges = self._enforce_monotonicity(x_clean, y_clean, edges)

        # Enforce minimum bin size by merging small bins
        edges = self._enforce_min_bin_size(x_clean, edges, min_samples_leaf)

        # L-R1: pass the clean (NaN-dropped) arrays to _compute_bin_stats
        # for consistency with _bin_with_optbinning path. _compute_bin_stats
        # drops NaN internally anyway, but the total_count used by WoE
        # should reflect clean-data counts.
        stats = self._compute_bin_stats(x_clean, y_clean, edges)

        return edges, stats

    def _cart_binning(self, x: np.ndarray, y: np.ndarray, min_samples_leaf: int) -> np.ndarray:
        """Find bin edges using a decision tree."""
        from sklearn.tree import DecisionTreeRegressor

        tree = DecisionTreeRegressor(
            max_leaf_nodes=self.max_n_bins,
            min_samples_leaf=min_samples_leaf,
        )
        tree.fit(x.reshape(-1, 1), y)

        # Extract thresholds from tree
        tree_struct = tree.tree_
        thresholds = []
        for node_id in range(tree_struct.node_count):
            if tree_struct.feature[node_id] != -2:  # not a leaf
                t = tree_struct.threshold[node_id]
                if not np.isnan(t):
                    thresholds.append(t)

        if len(thresholds) == 0:
            return np.array([-np.inf, np.inf])

        thresholds = sorted(set(thresholds))
        return np.array([-np.inf] + thresholds + [np.inf])

    def _quantile_binning(self, x: np.ndarray, n: int) -> np.ndarray:
        """Find bin edges using equal-frequency quantiles."""
        n_bins = min(self.max_n_bins, n)
        quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
        thresholds = np.unique(np.quantile(x, quantiles))
        return np.array([-np.inf] + list(thresholds) + [np.inf])

    def _uniform_binning(self, x: np.ndarray) -> np.ndarray:
        """Find bin edges using equal-width intervals."""
        x_min, x_max = x.min(), x.max()
        if x_min == x_max:
            return np.array([-np.inf, np.inf])
        thresholds = np.linspace(x_min, x_max, self.max_n_bins + 1)[1:-1]
        return np.array([-np.inf] + list(thresholds) + [np.inf])

    def _enforce_monotonicity(self, x: np.ndarray, y: np.ndarray, edges: np.ndarray) -> np.ndarray:
        """
        Enforce monotonicity constraint by merging non-monotonic adjacent bins.
        """
        if len(edges) <= 2:
            return edges

        trend = self.monotonic_trend
        if trend in ("auto", "auto_heuristic"):
            # Detect trend via Spearman correlation
            from scipy.stats import spearmanr

            corr, _ = spearmanr(x, y)
            trend = "ascending" if corr >= 0 else "descending"

        if trend in ("peak", "valley"):
            # For peak/valley, don't merge - just return edges as-is
            return edges

        # Compute bin means
        bin_indices = np.digitize(x, edges[1:-1])
        bin_means = []
        for i in range(len(edges) - 1):
            mask = bin_indices == i
            if mask.sum() > 0:
                bin_means.append(np.mean(y[mask]))
            else:
                bin_means.append(np.nan)

        # Iteratively merge non-monotonic adjacent bins
        changed = True
        while changed and len(edges) > 2:
            changed = False
            new_edges = [edges[0]]
            new_means = []

            bin_indices = np.digitize(x, edges[1:-1])
            bin_means = []
            for i in range(len(edges) - 1):
                mask = bin_indices == i
                if mask.sum() > 0:
                    bin_means.append(np.mean(y[mask]))
                else:
                    bin_means.append(np.nan)

            i = 0
            while i < len(bin_means):
                if i == len(bin_means) - 1:
                    new_edges.append(edges[i + 1])
                    new_means.append(bin_means[i])
                    i += 1
                else:
                    m1 = bin_means[i]
                    m2 = bin_means[i + 1]
                    violates = False

                    if not (np.isnan(m1) or np.isnan(m2)):
                        if trend == "ascending" and m1 > m2:
                            violates = True
                        elif trend == "descending" and m1 < m2:
                            violates = True

                    if violates:
                        # Merge bins i and i+1: skip the boundary between them
                        # Compute merged mean
                        mask_merged = (bin_indices == i) | (bin_indices == (i + 1))
                        merged_mean = np.mean(y[mask_merged]) if mask_merged.sum() > 0 else np.nan
                        new_means.append(merged_mean)
                        new_edges.append(edges[i + 2])
                        changed = True
                        i += 2
                    else:
                        new_edges.append(edges[i + 1])
                        new_means.append(bin_means[i])
                        i += 1

            if changed:
                edges = np.array(new_edges)

        return edges

    def _enforce_min_bin_size(self, x: np.ndarray, edges: np.ndarray, min_count: int) -> np.ndarray:
        """Merge bins that are too small."""
        if len(edges) <= 2:
            return edges

        changed = True
        while changed and len(edges) > 2:
            changed = False
            bin_indices = np.digitize(x, edges[1:-1])
            bin_counts = []
            for i in range(len(edges) - 1):
                bin_counts.append(np.sum(bin_indices == i))

            # Find smallest bin
            min_idx = np.argmin(bin_counts)
            if bin_counts[min_idx] < min_count:
                # Merge with smaller neighbor
                if min_idx == 0:
                    merge_with = 1
                elif min_idx == len(bin_counts) - 1:
                    merge_with = min_idx - 1
                else:
                    # Merge with smaller neighbor
                    if bin_counts[min_idx - 1] <= bin_counts[min_idx + 1]:
                        merge_with = min_idx - 1
                    else:
                        merge_with = min_idx + 1

                # Remove the boundary between them
                boundary_idx = min(min_idx, merge_with) + 1
                edges = np.delete(edges, boundary_idx)
                changed = True

        return edges

    def _compute_bin_stats(
        self, x: np.ndarray, y: np.ndarray, edges: np.ndarray
    ) -> List[Dict[str, float]]:
        """Compute per-bin statistics."""
        # Handle NaN: only use non-NaN observations
        mask = ~(np.isnan(x) | np.isnan(y))
        x_clean = x[mask]
        y_clean = y[mask]

        bin_indices = np.digitize(x_clean, edges[1:-1])
        stats = []

        for i in range(len(edges) - 1):
            bin_mask = bin_indices == i
            count = int(bin_mask.sum())
            if count > 0:
                mean_val = float(np.mean(y_clean[bin_mask]))
            else:
                mean_val = 0.0

            stats.append(
                {
                    "mean": mean_val,
                    "count": count,
                    "lower": float(edges[i]),
                    "upper": float(edges[i + 1]),
                }
            )

        return stats

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply binning transformation to data.

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Transformed data
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        for col in self._selected_columns:
            if col not in result.columns:
                continue

            edges = self._bin_edges[col]
            stats = self._bin_stats[col]
            x = result[col].values.astype(float)

            if self.output_type == "bin_index":
                # Integer bin index (0 to K-1)
                binned = np.digitize(x, edges[1:-1])
                # Handle NaN: digitize treats NaN as larger than all edges
                nan_mask = np.isnan(x)
                binned = binned.astype(float)
                binned[nan_mask] = np.nan
                result[col] = binned

            elif self.output_type == "bin_mean":
                # Replace with mean target value per bin
                binned = np.digitize(x, edges[1:-1])
                encoded = np.full(len(x), np.nan)
                for i, s in enumerate(stats):
                    mask = binned == i
                    encoded[mask] = s["mean"]
                nan_mask = np.isnan(x)
                encoded[nan_mask] = np.nan
                result[col] = encoded

            elif self.output_type == "woe":
                # Weight of Evidence encoding (continuous target approximation)
                binned = np.digitize(x, edges[1:-1])
                total_count = sum(s["count"] for s in stats)
                global_mean = (
                    sum(s["mean"] * s["count"] for s in stats) / total_count
                    if total_count > 0
                    else 0.0
                )
                encoded = np.full(len(x), np.nan)
                for i, s in enumerate(stats):
                    mask = binned == i
                    if s["count"] > 0 and abs(global_mean) > 1e-10:
                        # Use ratio of bin mean to global mean; handle
                        # negative means by using signed log ratio
                        ratio = s["mean"] / global_mean
                        if ratio > 0:
                            woe = np.log(ratio)
                        else:
                            # Negative ratio: use 0 to avoid log(negative)
                            woe = 0.0
                    else:
                        woe = 0.0
                    encoded[mask] = woe
                nan_mask = np.isnan(x)
                encoded[nan_mask] = np.nan
                result[col] = encoded

            elif self.output_type == "boundaries":
                # One-hot encoding per bin
                binned = np.digitize(x, edges[1:-1])
                nan_mask = np.isnan(x)
                for i in range(len(stats)):
                    col_name = f"{col}_bin_{i}"
                    bin_indicator = (binned == i).astype(float)
                    bin_indicator[nan_mask] = np.nan
                    result[col_name] = bin_indicator
                result = result.drop(columns=[col])

        return result

    def get_bin_info(self) -> Dict[str, Any]:
        """
        Get bin information for all columns.

        Returns
        -------
        dict
            Dictionary mapping column names to bin edges and statistics
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing bin info")
        return {
            col: {
                "edges": self._bin_edges[col].tolist(),
                "stats": self._bin_stats[col],
            }
            for col in self._selected_columns
        }
