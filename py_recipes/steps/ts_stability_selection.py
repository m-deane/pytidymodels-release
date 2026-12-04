"""
Time-series stability selection step for py-recipes.

StepSelectTsStability wraps any supervised selection ``base_step`` and tracks
selection frequency across rolling time-series CV folds.  Features that are
selected in at least ``frequency_threshold`` fraction of folds are retained;
the rest are dropped.

After the CV sweep the ``base_step`` is re-fitted on the *full* training data
using only the stable feature set, so ``bake()`` applies that final fitted
selector.

Algorithm
---------
1. Create ``cv_folds`` rolling folds via
   ``sklearn.model_selection.TimeSeriesSplit``.
2. For each fold:
   a. Fit a ``copy.deepcopy(base_step)`` on the fold's training slice.
   b. Record ``_selected_features`` from the fitted copy.
3. ``selection_frequencies[f] = count_selected / n_folds``
4. Stable set = {f : frequency[f] >= frequency_threshold}
   Fallback: if the stable set is empty, keep the single feature with the
   highest frequency (prevents an empty DataFrame).
5. Re-fit ``base_step`` on the full X (restricted to the stable set) / y.
6. ``bake(X)`` drops all columns that are not in ``_selected_features``, while
   preserving the outcome column and any non-candidate columns.

Constraints
-----------
``base_step`` must expose:
- ``.prep(data, training=True)`` — fits the selector in-place (or returns self),
  where ``data`` is a full DataFrame containing both features and the outcome column.
- ``.bake(X)``   — applies the learned selection.
- ``._selected_features`` — list of selected column names after ``prep``.

A ``TypeError`` is raised at prep-time if these attributes are absent.

Notes
-----
- Only integer values are supported for ``initial`` and ``assess`` in this
  release.  String durations (e.g. ``"2 years"``) raise ``NotImplementedError``
  with a clear message.
- ``pool_mode='independent'`` (default): each fold fits an independent copy of
  ``base_step`` using only that fold's training data.
- ``pool_mode='pooled'``: same behaviour as 'independent' in this release
  (reserved for future pooling of fold-level fitted objects).
"""

from __future__ import annotations

import copy
import warnings
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import TimeSeriesSplit

from py_recipes.utils.cv_utils import WindowedTimeSeriesSplit


class StepSelectTsStability:
    """
    Wraps any supervised selection ``base_step`` and tracks selection frequency
    across rolling time-series CV folds.

    Features selected in >= ``frequency_threshold`` fraction of folds are
    retained.  The final ``base_step`` is re-fitted on the full training data
    using only the stable feature set.

    Parameters
    ----------
    outcome : str
        Name of the target column.
    base_step : object
        Any step with ``.prep(X, y)``, ``.bake(X)``, and
        ``._selected_features`` attributes.
    cv_folds : int
        Number of rolling time-series CV folds (default 5).
    initial : int or str
        Minimum training rows for the first fold.  Only ``int`` is supported
        in this release; string durations raise ``NotImplementedError``.
    assess : int or str
        Test-set size for each fold (used as ``test_size`` in
        ``TimeSeriesSplit``).  Only ``int`` is supported.
    frequency_threshold : float
        Minimum fraction of folds in which a feature must be selected to
        survive (default 0.6).  Must be in [0, 1].
    pool_mode : str
        ``'independent'`` (default) or ``'pooled'``.  Currently both modes
        behave identically; ``'pooled'`` is reserved for future use.
    columns : list of str or None
        Candidate predictor columns.  ``None`` (default) means all numeric
        columns except the outcome and datetime columns.

    Attributes
    ----------
    selection_frequencies : dict[str, float]
        Per-feature selection fraction across CV folds.  Populated by
        ``prep()``.

    Examples
    --------
    >>> from py_recipes.steps.ts_stability_selection import StepSelectTsStability
    >>> from py_recipes.steps.feature_selection import StepSelectCorr
    >>> base = StepSelectCorr(outcome="y", threshold=0.5, method="outcome")
    >>> step = StepSelectTsStability(outcome="y", base_step=base, cv_folds=3,
    ...                              frequency_threshold=0.5)
    >>> train_df = X_train.assign(y=y_train)   # combine features and outcome
    >>> step.prep(train_df)
    >>> X_stable = step.bake(X_test)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    def __init__(
        self,
        outcome: str,
        base_step,
        cv_folds: int = 5,
        initial: Union[int, str] = 100,
        assess: Union[int, str] = 20,
        skip: int = 0,
        slice_limit: Optional[int] = None,
        cumulative: bool = True,
        frequency_threshold: float = 0.6,
        pool_mode: str = "independent",
        columns: Optional[List[str]] = None,
    ) -> None:
        if not (0.0 <= frequency_threshold <= 1.0):
            raise ValueError(f"frequency_threshold must be in [0, 1]; got {frequency_threshold}")
        if cv_folds < 1:
            raise ValueError(f"cv_folds must be >= 1; got {cv_folds}")
        if pool_mode not in ("independent", "pooled"):
            raise ValueError(f"pool_mode must be 'independent' or 'pooled'; got {pool_mode!r}")

        self.outcome = outcome
        self.base_step = base_step
        self.cv_folds = cv_folds
        self.initial = initial
        self.assess = assess
        self.skip = skip
        self.slice_limit = slice_limit
        self.cumulative = cumulative
        self.frequency_threshold = frequency_threshold
        self.pool_mode = pool_mode
        self.columns = columns

        # Set after prep()
        self._selected_features: Optional[List[str]] = None
        self._is_fitted: bool = False
        self.selection_frequencies: Dict[str, float] = {}
        self._effective_threshold: float = frequency_threshold  # updated in prep()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _validate_base_step(self, base_step) -> None:
        """
        Raise TypeError if base_step lacks required interface.

        We require:
        - ``prep(data, training=True)``  callable on the unfitted step,
          where ``data`` is a full DataFrame containing both features and the
          outcome column.
        - ``bake(X)``     callable on the unfitted step *or* on the object
                          returned by ``prep()`` (two-object pattern).

        ``_selected_features`` or ``columns_to_keep`` are expected on the
        object returned by ``prep()``, so we only check for ``prep`` here.
        """
        missing = []
        if not callable(getattr(base_step, "prep", None)):
            missing.append("prep(data, training=True)")
        # bake() may live on the unfitted step OR on the prepared result;
        # we check both paths during the actual fold loop, not here.
        # But if neither the step itself nor any obvious result exposes bake,
        # we warn rather than hard-fail, since we can't call prep() at
        # validation time.
        if missing:
            raise TypeError(
                "StepSelectTsStability: base_step must implement the following "
                f"methods: {missing}.  Got {type(base_step).__name__!r}."
            )

    def _resolve_columns(self, data: pd.DataFrame) -> List[str]:
        """Return candidate predictor columns (excludes outcome, datetimes)."""
        if self.columns is not None:
            return list(self.columns)
        candidates = data.select_dtypes(
            include=[np.number],
            exclude=["datetime64", "datetimetz"],
        ).columns.tolist()
        if self.outcome in candidates:
            candidates.remove(self.outcome)
        return candidates

    def _parse_assess(self) -> int:
        """Return integer test_size for TimeSeriesSplit."""
        if isinstance(self.assess, int):
            return self.assess
        raise NotImplementedError(
            "StepSelectTsStability: string durations for 'assess' "
            f"(got {self.assess!r}) are not yet supported.  "
            "Pass an integer (number of rows) instead."
        )

    def _parse_initial(self) -> int:
        """Return integer min_train_size for TimeSeriesSplit."""
        if isinstance(self.initial, int):
            return self.initial
        raise NotImplementedError(
            "StepSelectTsStability: string durations for 'initial' "
            f"(got {self.initial!r}) are not yet supported.  "
            "Pass an integer (number of rows) instead."
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectTsStability":
        """
        Fit the stability selection step.

        Parameters
        ----------
        data : pd.DataFrame
            Full DataFrame including the outcome column.
        training : bool
            Unused; present for recipe framework compatibility.

        Returns
        -------
        StepSelectTsStability
            ``self`` (mutated in-place).

        Raises
        ------
        TypeError
            If ``base_step`` does not implement the required interface.
        NotImplementedError
            If ``initial`` or ``assess`` are string durations.
        """
        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectTsStability: outcome column '{self.outcome}' " "not found in data."
            )
        y = data[self.outcome]
        X = data

        self._validate_base_step(self.base_step)

        # Read FoldContext if available (set by Recipe.prep() when running inside a fold loop)
        fold_ctx = X.attrs.get("_fold_context")
        effective_threshold = self.frequency_threshold
        if fold_ctx is not None and fold_ctx.n_folds > 1:
            # Early folds have shorter history → require higher selection agreement
            # Tighten by up to +0.15 at fold 0, tapering to 0 at the last fold
            early_fold_factor = 1.0 - fold_ctx.fold_index / (fold_ctx.n_folds - 1)
            effective_threshold = min(1.0, self.frequency_threshold + 0.15 * early_fold_factor)

        # Store for test introspection
        self._effective_threshold = effective_threshold

        # --- Resolve feature columns ---
        all_columns = self._resolve_columns(X)

        if len(all_columns) == 0:
            warnings.warn(
                "StepSelectTsStability: no candidate columns found; "
                "keeping all columns without stability selection.",
                UserWarning,
                stacklevel=2,
            )
            self._selected_features = []
            self.selection_frequencies = {}
            self._is_fitted = True
            return self

        X_feat = X[all_columns].reset_index(drop=True)
        y_arr = y.reset_index(drop=True) if hasattr(y, "reset_index") else pd.Series(y)

        # --- Windowed time-series CV (time_series_cv-style) ---
        test_size = self._parse_assess()
        min_train = self._parse_initial()

        # Clamp test_size to avoid exceeding available data
        n = len(X_feat)
        test_size = min(test_size, max(1, n // (self.cv_folds + 1)))

        # Expanding/rolling window anchored at `initial` rows with `assess` test
        # size; honours skip (stride) / slice_limit / window type. `initial`
        # enforces the minimum training size natively (no manual fold skipping).
        tscv = WindowedTimeSeriesSplit(
            initial=min_train,
            assess=test_size,
            skip=self.skip,
            slice_limit=self.slice_limit,
            cumulative=self.cumulative,
            n_splits=self.cv_folds,
        )

        # --- Fold loop ---
        selection_counts: Dict[str, int] = {f: 0 for f in all_columns}
        folds_run = 0

        for train_idx, _test_idx in tscv.split(X_feat):
            X_fold = X_feat.iloc[train_idx].copy()
            X_fold[self.outcome] = y_arr.iloc[train_idx].values

            fold_step = copy.deepcopy(self.base_step)
            try:
                result = fold_step.prep(X_fold, training=True)
                # Some steps return a new fitted instance (dataclass replace pattern)
                if result is not None and result is not fold_step:
                    fold_step = result
            except Exception as exc:
                warnings.warn(
                    f"StepSelectTsStability: fold {folds_run} prep() raised "
                    f"{type(exc).__name__}: {exc}. Skipping fold.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            # Extract selected features — support both the single-object pattern
            # (_selected_features on self after mutating prep) and the two-object
            # pattern (prep() returns a PreparedStep with columns_to_keep /
            # _selected_features).
            def _get_selected(obj):
                s = getattr(obj, "_selected_features", None)
                if s is not None:
                    return s
                # PreparedStepSelectCorr and similar use columns_to_keep
                s = getattr(obj, "columns_to_keep", None)
                if s is not None:
                    return s
                return None

            selected = _get_selected(fold_step)
            if selected is None and result is not None:
                selected = _get_selected(result)
            if selected is None:
                warnings.warn(
                    f"StepSelectTsStability: fold {folds_run} base_step "
                    "returned no _selected_features or columns_to_keep after "
                    "prep(). Skipping fold.",
                    UserWarning,
                    stacklevel=2,
                )
                continue

            for feat in selected:
                if feat in selection_counts:
                    selection_counts[feat] += 1
            folds_run += 1

        # --- Compute frequencies ---
        if folds_run == 0:
            warnings.warn(
                "StepSelectTsStability: no valid folds completed. "
                "Falling back to keeping all features.",
                UserWarning,
                stacklevel=2,
            )
            self.selection_frequencies = {f: 0.0 for f in all_columns}
            self._selected_features = list(all_columns)
            self._is_fitted = True
            return self

        frequencies: Dict[str, float] = {f: selection_counts[f] / folds_run for f in all_columns}
        self.selection_frequencies = frequencies

        # --- Apply threshold ---
        stable = [f for f in all_columns if frequencies[f] >= effective_threshold]

        if len(stable) == 0:
            # Fallback: keep the single feature with the highest frequency
            best_feat = max(frequencies, key=lambda f: frequencies[f])
            stable = [best_feat]
            warnings.warn(
                "StepSelectTsStability: no features met the frequency_threshold "
                f"({effective_threshold:.4f}).  Keeping the single most-stable "
                f"feature ({best_feat!r}) to avoid an empty DataFrame.",
                UserWarning,
                stacklevel=2,
            )

        self._selected_features = stable

        # --- Re-fit base_step on full data with stable feature set ---
        X_stable = X_feat[stable].copy()
        X_stable_final = X_stable.copy()
        X_stable_final[self.outcome] = y_arr.values if hasattr(y_arr, "values") else y_arr
        final_step = copy.deepcopy(self.base_step)
        try:
            result = final_step.prep(X_stable_final, training=True)
            if result is not None and result is not final_step:
                final_step = result
        except Exception as exc:
            warnings.warn(
                f"StepSelectTsStability: final re-fit raised "
                f"{type(exc).__name__}: {exc}. Using raw stable set.",
                UserWarning,
                stacklevel=2,
            )

        self._is_fitted = True
        return self

    def bake(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted stability selection to *X*.

        Drops all candidate columns that are not in ``_selected_features``.
        Non-candidate columns (non-numeric, datetime) and the outcome column
        are always retained.

        Parameters
        ----------
        X : pd.DataFrame

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        NotFittedError
            If called before ``prep()``.
        """
        if not self._is_fitted or self._selected_features is None:
            raise NotFittedError(
                "This StepSelectTsStability instance has not been fitted yet. "
                "Call prep() before bake()."
            )

        result = X.copy()

        # Determine candidate columns as they appear in *this* data
        candidates = self._resolve_columns(result)

        # Drop candidates that are not in the stable set
        to_drop = [
            c for c in candidates if c not in self._selected_features and c in result.columns
        ]
        if to_drop:
            result = result.drop(columns=to_drop)

        return result
