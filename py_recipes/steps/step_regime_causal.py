"""Point-in-time regime labels.

``StepDetectRegime`` fits ruptures once on the series it is given, so a later
level shift can relabel earlier rows. ``StepDetectRegimeCausal`` fits an
expanding window: the label at row ``t`` uses only that column's values at
positions ``<= t``. One ruptures fit per row. There is no full-sample fit and
no cache of a longer window.

``ruptures`` is the optional ``[regime]`` extra. A missing import is caught
here so ``import py_recipes`` still works when the extra is absent. ``prep``
raises ``ImportError`` in that case.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from py_recipes.selectors import resolve_selector, resolve_step_columns

try:
    import ruptures as rpt
except ImportError:  # optional [regime] extra
    rpt = None


def _resolve_columns(columns, data: pd.DataFrame) -> List[str]:
    if columns is None:
        return resolve_step_columns(None, data)
    if isinstance(columns, str):
        return [columns]
    if callable(columns):
        return list(resolve_selector(columns, data))
    return list(columns)


def _kept_breakpoints(
    values: np.ndarray,
    *,
    model: str,
    n_bkps: Optional[int],
    penalty: float,
    min_size: int,
) -> List[int]:
    """Interior breakpoints for one window.

    ``Binseg`` is used when ``n_bkps`` is set, otherwise ``Pelt`` with
    ``penalty``. The terminal breakpoint ruptures always appends is dropped.
    ``Binseg(n_bkps=k)`` still emits ``k`` splits on a flat window, where every
    split has zero cost gain. A zero-gain split is not a breakpoint: the
    window stays one regime (``regime_1``).
    """
    if rpt is None:
        raise ImportError(
            "ruptures is required for step_detect_regime_causal. "
            "Install it with: pip install ruptures"
        )
    n = int(len(values))
    if n_bkps is not None:
        if n < (int(n_bkps) + 1) * int(min_size):
            return []
        algo = rpt.Binseg(model=model, min_size=min_size).fit(values)
        raw = algo.predict(n_bkps=n_bkps)
    else:
        if n < 2 * int(min_size):
            return []
        algo = rpt.Pelt(model=model, min_size=min_size).fit(values)
        raw = algo.predict(pen=penalty)
    interior = [int(b) for b in raw if 0 < int(b) < n]
    if not interior:
        return []
    cost = algo.cost
    full = float(cost.error(0, n))
    segmented = 0.0
    start = 0
    for end in interior + [n]:
        segmented += float(cost.error(start, end))
        start = end
    gain = full - segmented
    if not np.isfinite(gain) or gain <= 1e-8 * (1.0 + abs(full)):
        return []
    return interior


def _labels_for_series(
    values: np.ndarray,
    *,
    model: str,
    n_bkps: Optional[int],
    penalty: float,
    min_size: int,
) -> List[str]:
    """One label per row. Row ``t`` is the segment of the last point of ``values[: t + 1]``."""
    n = int(len(values))
    if n == 0:
        return []
    first = max(int(min_size) - 1, 0)
    if first >= n:
        first = n - 1
    labels = ["regime_1"] * n
    for t in range(first, n):
        window = values[: t + 1]
        breakpoints = _kept_breakpoints(
            window, model=model, n_bkps=n_bkps, penalty=penalty, min_size=min_size
        )
        # The last point sits in the segment after every interior breakpoint.
        labels[t] = f"regime_{len(breakpoints) + 1}"
    # Rows before the first full window take that window's label only.
    # They still do not use any row after ``first``.
    for i in range(first):
        labels[i] = labels[first]
    return labels


@dataclass
class StepDetectRegimeCausal:
    """Detect regimes with an expanding, point-in-time window.

    The label at row ``t`` is computed from that column's values at positions
    ``<= t`` only. The step does not sort. ``prep`` stores one label per
    training row. ``bake`` writes those labels onto a frame of the same
    length. A longer frame repeats the last stored label. A shorter frame
    (typical ``bake(new_data)`` / ``predict``) also repeats that last label:
    it is a later window, not the prefix of training.

    Parameters
    ----------
    columns : selector, optional
        Columns to analyze. ``None`` uses the numeric-predictor default.
    model : str, default="l2"
        Ruptures cost model: "l2", "l1", "rbf", "normal", "ar".
    n_bkps : int or None, default=None
        Number of breakpoints. ``None`` uses penalty-based ``Pelt``.
        A set value uses ``Binseg``.
    penalty : float, default=3.0
        Penalty passed to ``Pelt`` when ``n_bkps`` is ``None``.
    min_size : int, default=10
        Minimum segment size. The walk starts at row ``min_size - 1``.
    prefix : str, default="regime_"
        Prefix for output column names. The column is ``f"{prefix}{column}"``.
    date_column : str or None, default=None
        Accepted so the constructor matches ``StepDetectRegime``. Labels follow
        frame order. This column is not used to sort or to place breaks.
    skip : bool, default=False
        Skip this step.
    id : str or None, default=None
        Unique identifier for this step.
    """

    columns: Union[None, str, List[str], Callable] = None
    model: str = "l2"
    n_bkps: Optional[int] = None
    penalty: float = 3.0
    min_size: int = 10
    prefix: str = "regime_"
    date_column: Optional[str] = None
    skip: bool = False
    id: Optional[str] = None

    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _labels: Dict[str, List[str]] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepDetectRegimeCausal":
        """Fit one expanding-window segmentation per training row."""
        if rpt is None:
            raise ImportError(
                "ruptures is required for step_detect_regime_causal. "
                "Install it with: pip install ruptures"
            )
        if self.skip or not training:
            return self

        value_cols = _resolve_columns(self.columns, data)
        if len(value_cols) == 0:
            warnings.warn("No columns to process in step_detect_regime_causal")
            prepared = replace(self)
            prepared._selected_columns = []
            prepared._labels = {}
            prepared._is_prepared = True
            return prepared

        labels: Dict[str, List[str]] = {}
        for col in value_cols:
            if col not in data.columns:
                continue
            try:
                values = np.ascontiguousarray(data[col].to_numpy(dtype=float, copy=True))
            except (TypeError, ValueError) as exc:
                warnings.warn(f"Regime detection failed for column '{col}': {exc}")
                labels[col] = ["regime_1"] * len(data)
                continue
            try:
                labels[col] = _labels_for_series(
                    values,
                    model=self.model,
                    n_bkps=self.n_bkps,
                    penalty=self.penalty,
                    min_size=self.min_size,
                )
            except Exception as exc:
                warnings.warn(f"Regime detection failed for column '{col}': {exc}")
                labels[col] = ["regime_1"] * len(data)

        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._labels = labels
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Write the stored point-in-time labels.

        Same-length frames get the training labels. Longer frames keep those
        labels and repeat the last one. Shorter frames (a separate
        ``new_data`` window) also repeat the last label: indexing
        ``stored[i]`` would stamp early-training regimes onto the first
        prediction rows.
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")
        if self.skip:
            return data

        result = data.copy()
        n = len(result)
        for col in self._selected_columns:
            stored = self._labels.get(col)
            if stored is None:
                continue
            feature_name = f"{self.prefix}{col}"
            if not stored:
                result[feature_name] = "regime_1"
                continue
            last = stored[-1]
            n_stored = len(stored)
            if n == n_stored:
                result[feature_name] = list(stored)
            elif n > n_stored:
                result[feature_name] = list(stored) + [last] * (n - n_stored)
            else:
                result[feature_name] = [last] * n
        return result
