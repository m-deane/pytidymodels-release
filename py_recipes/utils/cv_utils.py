"""
Cross-validation utilities for py_recipes feature selection steps.

Provides reusable CV splitter classes that follow the sklearn splitter interface.
"""

import warnings
import numpy as np
from typing import Any, Iterator, Optional, Tuple


class BlockedTimeSeriesSplit:
    """
    Blocked time series cross-validation with optional gap.

    Divides the time series into ``n_splits + 1`` contiguous blocks of equal
    size, then uses each block *i* as the test set with all prior blocks
    (0 … i-1) as the train set.  An optional *gap* of samples is skipped
    between the end of train and the start of test to prevent leakage from
    temporally-adjacent observations.

    This is a deterministic, non-shuffling splitter — appropriate for
    time-ordered data.  It follows the sklearn ``BaseCrossValidator`` interface
    so it can be passed directly to ``cross_val_score``, ``GridSearchCV``, etc.

    Parameters
    ----------
    n_splits : int, default=5
        Number of CV splits (folds).  Must be >= 1.
    gap : int, default=0
        Number of samples to exclude between the end of the train set and the
        start of the test set.  Set gap > 0 when adjacent observations share
        information (e.g. overlapping rolling windows, same-day measurements).

    Examples
    --------
    >>> import numpy as np
    >>> X = np.arange(50).reshape(50, 1)
    >>> cv = BlockedTimeSeriesSplit(n_splits=3, gap=2)
    >>> for train_idx, test_idx in cv.split(X):
    ...     print(f"train={train_idx[[0,-1]]}, test={test_idx[[0,-1]]}")
    """

    def __init__(self, n_splits: int = 5, gap: int = 0) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        if gap < 0:
            raise ValueError(f"gap must be >= 0, got {gap}")
        self.n_splits = n_splits
        self.gap = gap

    def split(
        self,
        X,
        y=None,
        groups=None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate (train_indices, test_indices) pairs.

        Parameters
        ----------
        X : array-like of shape (n_samples, …)
            Training data; only ``len(X)`` / ``X.shape[0]`` is used.
        y : ignored
        groups : ignored

        Yields
        ------
        train : np.ndarray of int
            Indices of training samples (all blocks before the current test block).
        test : np.ndarray of int
            Indices of test samples (current block, offset by *gap*).
        """
        n_samples = len(X) if hasattr(X, "__len__") else X.shape[0]
        # Each block occupies roughly n_samples / (n_splits + 1) samples.
        test_size = n_samples // (self.n_splits + 1)

        for i in range(self.n_splits):
            train_end = test_size * (i + 1)
            test_start = train_end + self.gap
            test_end = min(test_start + test_size, n_samples)

            # Skip fold if gap pushes test_start beyond the available data.
            if test_start >= n_samples:
                break

            train_indices = np.arange(0, train_end)
            test_indices = np.arange(test_start, test_end)

            if len(test_indices) > 0:
                yield train_indices, test_indices

    def get_n_splits(
        self,
        X=None,
        y=None,
        groups=None,
    ) -> int:
        """Return the number of splitting iterations."""
        return self.n_splits


class WindowedTimeSeriesSplit:
    """Expanding/rolling-window time-series CV over ROW indices.

    Mirrors the integer-window semantics of ``py_rsample.time_series_cv`` so a
    recipe feature-selection step can configure its internal CV with the same
    controls a user sets for the outer resampling scheme (initial / assess /
    skip / lag / slice_limit / window type), but operating on the row order of
    the (time-ordered) feature matrix rather than a date column.

    Sklearn-compatible: ``split(X, y=None, groups=None)`` yields
    ``(train_indices, test_indices)`` integer arrays.

    Parameters
    ----------
    initial : int or None
        Size (in rows) of the first training window. ``None`` derives a value
        from ``n_splits`` so behaviour is sane when only a fold count is given.
    assess : int or None
        Size (in rows) of each assessment (test) window. ``None`` derives from
        ``n_splits`` (``n_rows // (n_splits + 1)``).
    skip : int, default 0
        Extra rows to advance between consecutive folds; the stride is
        ``assess + skip`` (matching ``time_series_cv``'s ``skip``).
    lag : int, default 0
        Gap between the end of train and the start of test (forecast horizon /
        embargo), matching ``time_series_cv``'s ``lag``.
    slice_limit : int or None
        Maximum number of folds (the first ``slice_limit`` slices are kept).
    cumulative : bool, default True
        Expanding window (train grows from row 0) when True; rolling window
        (fixed ``initial`` size) when False.
    n_splits : int, default 5
        Fallback fold count used to derive ``initial`` / ``assess`` when they
        are not given explicitly.
    """

    def __init__(
        self,
        initial: Optional[int] = None,
        assess: Optional[int] = None,
        skip: int = 0,
        lag: int = 0,
        slice_limit: Optional[int] = None,
        cumulative: bool = True,
        n_splits: int = 5,
    ) -> None:
        if n_splits < 1:
            raise ValueError(f"n_splits must be >= 1, got {n_splits}")
        if skip < 0:
            raise ValueError(f"skip must be >= 0, got {skip}")
        if lag < 0:
            raise ValueError(f"lag must be >= 0, got {lag}")
        if slice_limit is not None and slice_limit < 1:
            raise ValueError(f"slice_limit must be >= 1, got {slice_limit}")
        self.initial = initial
        self.assess = assess
        self.skip = skip
        self.lag = lag
        self.slice_limit = slice_limit
        self.cumulative = cumulative
        self.n_splits = n_splits

    def _resolve_windows(self, n_samples: int) -> Tuple[int, int]:
        """Resolve concrete (initial, assess) row counts for ``n_samples`` rows."""
        assess = self.assess if self.assess else max(1, n_samples // (self.n_splits + 1))
        initial = self.initial if self.initial else max(1, n_samples - assess * self.n_splits)
        return int(initial), int(assess)

    def split(
        self,
        X,
        y=None,
        groups=None,
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        n_samples = len(X) if hasattr(X, "__len__") else X.shape[0]
        initial, assess = self._resolve_windows(n_samples)

        train_end = initial
        n_yielded = 0
        # Same recurrence as py_rsample.time_series_cv's integer path:
        # test_start = train_end + lag; advance train_end by skip + assess.
        while True:
            test_start = train_end + self.lag
            test_end = test_start + assess
            if test_end > n_samples:
                break
            if self.cumulative:
                train_indices = np.arange(0, train_end)
            else:
                train_indices = np.arange(max(0, train_end - initial), train_end)
            test_indices = np.arange(test_start, test_end)
            if len(test_indices) > 0:
                yield train_indices, test_indices
                n_yielded += 1
                if self.slice_limit is not None and n_yielded >= self.slice_limit:
                    break
            train_end += self.skip + assess

    def get_n_splits(self, X=None, y=None, groups=None) -> int:
        if X is None:
            if self.slice_limit is not None:
                return self.slice_limit
            return self.n_splits
        return sum(1 for _ in self.split(X))


#: Canonical set of cv_type values accepted by feature-selection steps.
CV_TYPES = ("timeseries", "blocked", "kfold")


def resolve_cv_splitter(
    cv_type: str = "timeseries",
    n_splits: int = 5,
    gap: int = 0,
    random_state: Optional[int] = None,
    step_name: str = "feature selection",
    warn_on_leaky: bool = True,
    initial: Optional[int] = None,
    assess: Optional[int] = None,
    skip: int = 0,
    slice_limit: Optional[int] = None,
    cumulative: bool = True,
) -> Any:
    """Return a leak-safe CV splitter for a recipe feature-selection step.

    This is the single source of truth for the ``cv_type`` → splitter mapping
    across selection steps, so every step defaults to a time-series-safe
    splitter, honours ``gap`` consistently, and emits the same warning when a
    caller asks for a non-temporal scheme on (assumed time-ordered) recipe data.

    Recipe steps only ever see the outer *training* split during ``prep()`` (the
    tuning/backtest layer hands them training rows only), so this helper governs
    how that training data is sub-divided internally — using a shuffled ``kfold``
    here lets later observations inform earlier folds, which is look-ahead
    leakage for time series even though no outer-test rows are involved.

    Parameters
    ----------
    cv_type : {"timeseries", "blocked", "kfold"}, default "timeseries"
        - ``"timeseries"``: sklearn ``TimeSeriesSplit`` (expanding window; ``gap`` honoured).
        - ``"blocked"``: :class:`BlockedTimeSeriesSplit` (contiguous blocks; ``gap`` honoured).
        - ``"kfold"``: shuffled ``KFold`` — NOT time-safe; emits a ``UserWarning``.
    n_splits : int, default 5
        Number of folds. Must be >= 2.
    gap : int, default 0
        Samples skipped between train and test (purge/embargo). Honoured by
        ``timeseries`` and ``blocked``; ignored by ``kfold``.
    random_state : int or None, default None
        Seed for the ``kfold`` shuffle only (the temporal splitters are deterministic).
    step_name : str, default "feature selection"
        Step name used in the leakage warning message.
    warn_on_leaky : bool, default True
        When True, emit a ``UserWarning`` if ``cv_type`` resolves to a
        non-temporal (shuffled) split.
    initial : int or None, default None
        Initial training-window size in rows. When ``initial`` or ``assess`` or
        ``slice_limit`` or a non-zero ``skip`` is given on a temporal ``cv_type``,
        a :class:`WindowedTimeSeriesSplit` is returned (full time_series_cv-style
        windowing) instead of a plain ``TimeSeriesSplit`` / ``BlockedTimeSeriesSplit``.
    assess : int or None, default None
        Assessment (test) window size in rows for the windowed splitter.
    skip : int, default 0
        Extra rows advanced between folds (stride ``assess + skip``) for the
        windowed splitter.
    slice_limit : int or None, default None
        Maximum number of folds for the windowed splitter.
    cumulative : bool, default True
        Expanding (True) vs rolling (False) window for the windowed splitter.

    Returns
    -------
    A splitter exposing the sklearn ``split(X, y=None, groups=None)`` interface.

    Raises
    ------
    ValueError
        If ``cv_type`` is not one of :data:`CV_TYPES`.
    """
    from sklearn.model_selection import KFold, TimeSeriesSplit

    ct = (cv_type or "timeseries").lower()
    if ct == "kfold":
        if warn_on_leaky:
            warnings.warn(
                f"{step_name}: cv_type='kfold' shuffles rows, so future "
                "observations can leak into earlier training folds for "
                "time-ordered data. Use cv_type='timeseries' (default) or "
                "'blocked' for time series; reserve 'kfold' for i.i.d. data.",
                UserWarning,
                stacklevel=3,
            )
        return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    if ct not in ("timeseries", "blocked"):
        raise ValueError(f"{step_name}: unknown cv_type={cv_type!r}; expected one of {CV_TYPES}.")

    # Full time_series_cv-style windowing requested → row-index windowed split.
    window_requested = (
        initial is not None or assess is not None or slice_limit is not None or bool(skip)
    )
    if window_requested:
        return WindowedTimeSeriesSplit(
            initial=initial,
            assess=assess,
            skip=skip,
            lag=gap,
            slice_limit=slice_limit,
            # 'blocked' implies a fixed (rolling) window; otherwise honour `cumulative`.
            cumulative=False if ct == "blocked" else cumulative,
            n_splits=n_splits,
        )

    if ct == "blocked":
        return BlockedTimeSeriesSplit(n_splits=n_splits, gap=gap)
    return TimeSeriesSplit(n_splits=n_splits, gap=gap)


def warn_non_timeseries_cv(step_name: str, detail: str = "") -> None:
    """Emit a standard warning for steps that internally use a non-time-series CV.

    Used by steps whose underlying library performs its own (shuffled / K-fold)
    cross-validation that cannot be replaced with a temporal splitter without an
    API change. Surfacing this keeps the "use training data only / no look-ahead"
    contract honest rather than silently leaking for time-ordered data.
    """
    msg = (
        f"{step_name}: this step uses a non-time-series (shuffled K-fold) "
        "cross-validation internally, which can leak future information for "
        "time-ordered data."
    )
    if detail:
        msg = f"{msg} {detail}"
    warnings.warn(msg, UserWarning, stacklevel=3)


__all__ = [
    "BlockedTimeSeriesSplit",
    "WindowedTimeSeriesSplit",
    "CV_TYPES",
    "resolve_cv_splitter",
    "warn_non_timeseries_cv",
]
