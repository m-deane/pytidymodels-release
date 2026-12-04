"""
Breakpoint Dummies step: detect structural breakpoints in numeric predictors
and create segment membership dummy features.

Implements PELT and Binary Segmentation natively for the l2 cost model,
with optional fallback to the ruptures library if installed.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Literal
import warnings
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Native changepoint detection algorithms
# ---------------------------------------------------------------------------


def _cost_l2(cumsums: np.ndarray, cumsq: np.ndarray, start: int, end: int) -> float:
    """L2 (mean-shift) cost for segment [start, end)."""
    n = end - start
    if n <= 0:
        return 0.0
    seg_sum = cumsums[end] - cumsums[start]
    seg_sumsq = cumsq[end] - cumsq[start]
    return seg_sumsq - (seg_sum**2) / n


def _cost_l1(sorted_data: np.ndarray, start: int, end: int) -> float:
    """L1 (median-shift) cost for segment [start, end)."""
    n = end - start
    if n <= 0:
        return 0.0
    segment = sorted_data[start:end]
    median = np.median(segment)
    return np.sum(np.abs(segment - median))


def _cost_normal(cumsums: np.ndarray, cumsq: np.ndarray, start: int, end: int) -> float:
    """Normal (mean+variance shift) cost for segment [start, end).
    Negative log-likelihood of Gaussian with MLE mean and variance."""
    n = end - start
    if n <= 1:
        return 0.0
    seg_sum = cumsums[end] - cumsums[start]
    seg_sumsq = cumsq[end] - cumsq[start]
    mean = seg_sum / n
    var = seg_sumsq / n - mean**2
    if var <= 0:
        var = 1e-10
    return n * (np.log(var) + 1)


def _pelt_l2(
    data: np.ndarray,
    penalty: float,
    min_size: int = 10,
) -> List[int]:
    """
    PELT algorithm for l2 cost model.

    Returns list of breakpoint indices (exclusive: positions where new
    segments start, excluding 0 and including n).
    """
    n = len(data)
    if n < 2 * min_size:
        return [n]

    # Precompute cumulative sums for O(1) cost evaluation
    cumsums = np.zeros(n + 1)
    cumsq = np.zeros(n + 1)
    for i in range(n):
        cumsums[i + 1] = cumsums[i] + data[i]
        cumsq[i + 1] = cumsq[i] + data[i] ** 2

    # Dynamic programming arrays
    best_cost = np.full(n + 1, np.inf)
    best_cost[0] = -penalty  # So that first segment cost + penalty = cost(0,t)
    last_change = np.zeros(n + 1, dtype=int)
    candidates = [0]

    for t in range(min_size, n + 1):
        # Evaluate all candidate change-points
        costs = np.array(
            [
                best_cost[s] + _cost_l2(cumsums, cumsq, s, t) + penalty
                for s in candidates
                if (t - s) >= min_size
            ]
        )
        valid_cands = [s for s in candidates if (t - s) >= min_size]

        if len(costs) == 0:
            continue

        best_idx = np.argmin(costs)
        best_cost[t] = costs[best_idx]
        last_change[t] = valid_cands[best_idx]

        # Prune candidates (PELT pruning step)
        new_candidates = []
        for s in candidates:
            if (t - s) >= min_size:
                if best_cost[s] + _cost_l2(cumsums, cumsq, s, t) <= best_cost[t]:
                    new_candidates.append(s)
            else:
                new_candidates.append(s)
        new_candidates.append(t)
        candidates = new_candidates

    # Backtrack to find change-points
    breakpoints = []
    idx = n
    while idx > 0:
        cp = last_change[idx]
        if cp > 0:
            breakpoints.append(cp)
        idx = cp

    breakpoints.sort()
    breakpoints.append(n)
    return breakpoints


def _binseg_l2(
    data: np.ndarray,
    n_breakpoints: int,
    min_size: int = 10,
    penalty: Optional[float] = None,
) -> List[int]:
    """
    Binary Segmentation algorithm for l2 cost model.

    Parameters
    ----------
    data : 1D array
    n_breakpoints : int
        Maximum number of breakpoints to find.
    min_size : int
        Minimum segment size.
    penalty : float or None
        If provided, stop when improvement < penalty.

    Returns
    -------
    List of breakpoint indices (positions where segments end).
    """
    n = len(data)
    if n < 2 * min_size:
        return [n]

    cumsums = np.zeros(n + 1)
    cumsq = np.zeros(n + 1)
    for i in range(n):
        cumsums[i + 1] = cumsums[i] + data[i]
        cumsq[i + 1] = cumsq[i] + data[i] ** 2

    # Current segments: list of (start, end) tuples
    segments = [(0, n)]
    breakpoints = []

    for _ in range(n_breakpoints):
        best_gain = -np.inf
        best_split = None
        best_seg_idx = None

        for seg_idx, (start, end) in enumerate(segments):
            seg_len = end - start
            if seg_len < 2 * min_size:
                continue

            base_cost = _cost_l2(cumsums, cumsq, start, end)

            for t in range(start + min_size, end - min_size + 1):
                left_cost = _cost_l2(cumsums, cumsq, start, t)
                right_cost = _cost_l2(cumsums, cumsq, t, end)
                gain = base_cost - (left_cost + right_cost)
                if gain > best_gain:
                    best_gain = gain
                    best_split = t
                    best_seg_idx = seg_idx

        if best_split is None:
            break

        if penalty is not None and best_gain < penalty:
            break

        # Split the best segment
        start, end = segments[best_seg_idx]
        segments[best_seg_idx] = (start, best_split)
        segments.insert(best_seg_idx + 1, (best_split, end))
        breakpoints.append(best_split)

    breakpoints.sort()
    breakpoints.append(n)
    return breakpoints


def _detect_breakpoints_native(
    data: np.ndarray,
    method: str = "pelt",
    n_breakpoints: Union[int, str] = "auto",
    cost_model: str = "l2",
    min_segment_size: int = 10,
    penalty: Optional[float] = None,
) -> List[int]:
    """
    Detect breakpoints using native implementations.

    Returns list of breakpoint INDICES (positions in data where a new segment begins).
    Does NOT include 0 or n as breakpoints; those are segment boundaries.
    """
    n = len(data)

    # Compute default penalty if not provided
    if penalty is None:
        sigma2 = np.var(data) if np.var(data) > 0 else 1.0
        penalty = np.log(n) * 2 * sigma2

    if method == "pelt":
        if cost_model != "l2":
            # PELT is only implemented for l2; fall back to binseg for others
            method = "binseg"
        else:
            raw = _pelt_l2(data, penalty=penalty, min_size=min_segment_size)
            # raw contains segment end points; convert to internal breakpoints
            # (exclude the final n)
            return [bp for bp in raw if bp < n]

    if method == "supf":
        # Single break at the sup-F (Quandt-Andrews) date; needs no ruptures.
        from py_recipes.steps.break_tests import sup_f_test

        if n < 2 * min_segment_size:
            return []
        res = sup_f_test(data, trim=min(0.45, max(min_segment_size / n, 0.05)), n_boot=0)
        return [res["break_index"]]

    if method in ("binseg", "bottomup", "window"):
        # For non-pelt methods, we need a target number of breakpoints
        if n_breakpoints == "auto":
            # Use penalty-based: run binseg with penalty stopping
            max_bps = max(1, n // (2 * min_segment_size))
            raw = _binseg_l2(
                data, n_breakpoints=max_bps, min_size=min_segment_size, penalty=penalty
            )
        else:
            raw = _binseg_l2(data, n_breakpoints=int(n_breakpoints), min_size=min_segment_size)
        return [bp for bp in raw if bp < n]

    raise ValueError(f"Unknown method: {method}")


def _detect_breakpoints_ruptures(
    data: np.ndarray,
    method: str = "pelt",
    n_breakpoints: Union[int, str] = "auto",
    cost_model: str = "l2",
    min_segment_size: int = 10,
    penalty: Optional[float] = None,
) -> List[int]:
    """Detect breakpoints using the ruptures library."""
    import ruptures as rpt

    n = len(data)
    signal = data.reshape(-1, 1)

    model_map = {
        "pelt": rpt.Pelt,
        "binseg": rpt.Binseg,
        "bottomup": rpt.BottomUp,
        "window": rpt.Window,
    }

    if method not in model_map:
        raise ValueError(f"Unknown method: {method}. Choose from: {list(model_map.keys())}")

    algo_cls = model_map[method]

    if method == "window":
        algo = algo_cls(model=cost_model, min_size=min_segment_size, width=min_segment_size)
    else:
        algo = algo_cls(model=cost_model, min_size=min_segment_size)

    algo.fit(signal)

    if method == "pelt" or n_breakpoints == "auto":
        if penalty is None:
            sigma2 = np.var(data) if np.var(data) > 0 else 1.0
            penalty = np.log(n) * 2 * sigma2
        result = algo.predict(pen=penalty)
    else:
        result = algo.predict(n_bkps=int(n_breakpoints))

    # ruptures returns segment ends including n; convert to internal breakpoints
    return [bp for bp in result if bp < n]


@dataclass
class StepBreakpointDummies:
    """Create dummy features from detected breakpoints in numeric predictors.

    For each selected numeric predictor, detects structural breakpoints
    (change in mean/variance) and creates binary dummy variables indicating
    which segment each observation belongs to. This extends step_detect_regime
    (which operates on the response) to predictor variables.

    Parameters
    ----------
    columns : list of str or selector, optional
        Numeric columns to analyze. Default: all numeric predictors.
    n_breakpoints : int or str, default='auto'
        Number of breakpoints to detect per column. 'auto' uses penalty-based
        selection. Integer specifies exact count.
    method : str, default='pelt'
        Change point detection algorithm:
        'pelt' - Pruned Exact Linear Time (fast, exact for parametric models)
        'binseg' - Binary Segmentation (fast, approximate)
        'bottomup' - Bottom-Up segmentation
        'window' - Window-based sliding detection
    cost_model : str, default='l2'
        Cost function: 'l2' (mean shift), 'l1' (median shift),
        'rbf' (kernel-based), 'normal' (mean+variance shift).
    min_segment_size : int, default=10
        Minimum number of observations per segment.
    penalty : float, optional
        Penalty for adding a breakpoint (only used with n_breakpoints='auto').
        Default uses BIC penalty = log(n) * 2 * sigma^2.
    encoding : str, default='dummies'
        Output encoding: 'dummies' (one-hot per segment), 'ordinal' (integer 0..K).
    drop_original : bool, default=False
        Whether to drop original columns.
    skip : bool, default=False
        Skip this step during prep/bake.
    id : str, optional
        Unique identifier for this step.
    """

    columns: Union[None, str, List[str], Callable] = None
    n_breakpoints: Union[int, str] = "auto"
    method: str = "pelt"
    cost_model: str = "l2"
    min_segment_size: int = 10
    penalty: Optional[float] = None
    encoding: str = "dummies"
    drop_original: bool = False
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _breakpoint_values: Dict[str, List[float]] = field(default_factory=dict, init=False, repr=False)
    _resolved_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if isinstance(self.n_breakpoints, int) and self.n_breakpoints < 0:
            raise ValueError(f"n_breakpoints must be >= 0 or 'auto', got {self.n_breakpoints}")
        if isinstance(self.n_breakpoints, str) and self.n_breakpoints != "auto":
            raise ValueError(f"n_breakpoints must be int or 'auto', got '{self.n_breakpoints}'")
        if self.method not in ("pelt", "binseg", "bottomup", "window"):
            raise ValueError(
                f"method must be 'pelt', 'binseg', 'bottomup', or 'window', " f"got '{self.method}'"
            )
        if self.cost_model not in ("l2", "l1", "rbf", "normal"):
            raise ValueError(
                f"cost_model must be 'l2', 'l1', 'rbf', or 'normal', " f"got '{self.cost_model}'"
            )
        if self.min_segment_size < 2:
            raise ValueError(f"min_segment_size must be >= 2, got {self.min_segment_size}")
        if self.encoding not in ("dummies", "ordinal"):
            raise ValueError(f"encoding must be 'dummies' or 'ordinal', got '{self.encoding}'")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare step: detect breakpoints in each column, store breakpoint VALUES.

        Breakpoints are stored as the X-values at the breakpoint locations so
        that new data can be segmented by comparing X values to stored thresholds.

        Parameters
        ----------
        data : DataFrame
            Training data.
        training : bool
            Whether this is training data.

        Returns
        -------
        self (new instance with prepared state)
        """
        if self.skip or not training:
            return self

        from py_recipes.selectors import resolve_selector, resolve_step_columns

        if self.columns is None:
            # Default to numeric PREDICTORS (outcome excluded) with the
            # univariate all_numeric() fallback — breakpoint dummies are
            # derived features; detecting regime changes in the target and
            # encoding them as predictors would leak it in the multivariate
            # case.
            cols = [
                c
                for c in resolve_step_columns(None, data)
                if pd.api.types.is_numeric_dtype(data[c])
            ]
        elif callable(self.columns):
            cols = [
                c
                for c in resolve_step_columns(self.columns, data)
                if pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            cols = resolve_selector(self.columns, data)
            cols = [c for c in cols if pd.api.types.is_numeric_dtype(data[c])]

        if len(cols) == 0:
            raise ValueError("No numeric columns found for breakpoint detection")

        breakpoint_values: Dict[str, List[float]] = {}

        # Check if ruptures is available
        try:
            import ruptures  # noqa: F401

            use_ruptures = True
        except ImportError:
            use_ruptures = False

        for col in cols:
            x = data[col].values.astype(float)
            # Remove NaN for breakpoint detection
            valid_mask = ~np.isnan(x)
            x_clean = x[valid_mask]

            if len(x_clean) < 2 * self.min_segment_size:
                # Too short: no breakpoints
                breakpoint_values[col] = []
                continue

            # Detect breakpoints on x_clean in TEMPORAL order so the returned
            # indices correspond to actual time positions, not value-quantile
            # positions. (Sorting by value before PELT/BinSeg finds quantile
            # boundaries, not temporal structural breaks — see C6.)
            try:
                if (
                    use_ruptures
                    and self.method != "supf"
                    and self.cost_model in ("l2", "l1", "rbf", "normal")
                ):
                    bp_indices = _detect_breakpoints_ruptures(
                        x_clean,
                        method=self.method,
                        n_breakpoints=self.n_breakpoints,
                        cost_model=self.cost_model,
                        min_segment_size=self.min_segment_size,
                        penalty=self.penalty,
                    )
                else:
                    bp_indices = _detect_breakpoints_native(
                        x_clean,
                        method=self.method,
                        n_breakpoints=self.n_breakpoints,
                        cost_model=self.cost_model,
                        min_segment_size=self.min_segment_size,
                        penalty=self.penalty,
                    )
            except Exception as e:
                warnings.warn(
                    f"Breakpoint detection failed for column '{col}': {e}",
                    RuntimeWarning,
                    stacklevel=2,
                )
                breakpoint_values[col] = []
                continue

            # Convert breakpoint indices (positions in the temporal order of
            # x_clean) to threshold values using the midpoint of adjacent
            # temporal-order values. The bake() step will use these thresholds
            # to assign regime membership.
            thresholds = []
            for bp in bp_indices:
                if 0 < bp < len(x_clean):
                    threshold = (x_clean[bp - 1] + x_clean[bp]) / 2.0
                    thresholds.append(float(threshold))

            breakpoint_values[col] = sorted(set(thresholds))

        prepared = replace(self)
        prepared._breakpoint_values = breakpoint_values
        prepared._resolved_columns = cols
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Assign each observation to a segment based on stored breakpoint values.

        Parameters
        ----------
        data : DataFrame
            Data to transform.

        Returns
        -------
        DataFrame
            Data with segment dummy/ordinal columns added.
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        for col in self._resolved_columns:
            if col not in result.columns:
                continue

            thresholds = self._breakpoint_values.get(col, [])
            x = result[col].values.astype(float)
            # NaN comparisons (`nan >= threshold`) always evaluate False, so an
            # unmasked NaN would silently fall through to segment 0 -- making a
            # missing observation indistinguishable from a genuine lowest-regime
            # one. Track NaN positions and propagate them as NaN in the output
            # instead of counting them as a segment.
            nan_mask = np.isnan(x)

            # Assign segment indices: segment 0 for x < threshold[0],
            # segment 1 for threshold[0] <= x < threshold[1], etc.
            segments = np.zeros(len(x), dtype=int)
            for i, threshold in enumerate(thresholds):
                segments += (x >= threshold).astype(int)

            n_segments = len(thresholds) + 1

            if self.encoding == "ordinal":
                if nan_mask.any():
                    segment_col = segments.astype(float)
                    segment_col[nan_mask] = np.nan
                    result[f"{col}_segment"] = segment_col
                else:
                    result[f"{col}_segment"] = segments
            else:
                # One-hot dummies
                for seg in range(n_segments):
                    dummy = (segments == seg).astype(int)
                    if nan_mask.any():
                        dummy = dummy.astype(float)
                        dummy[nan_mask] = np.nan
                    result[f"{col}_segment_{seg}"] = dummy

        if self.drop_original:
            cols_to_drop = [c for c in self._resolved_columns if c in result.columns]
            result = result.drop(columns=cols_to_drop)

        return result

    def get_breakpoints(self) -> Dict[str, List[float]]:
        """
        Get detected breakpoint values for each column.

        Returns
        -------
        dict
            Mapping from column name to list of breakpoint threshold values.
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing breakpoints")
        return dict(self._breakpoint_values)
