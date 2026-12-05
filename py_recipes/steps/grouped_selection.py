"""
Two-phase grouped feature selection for panel / hierarchical data.

StepSelectGrouped implements a "pooled-then-prune" strategy:

Phase 1 (global): fit ``global_step`` on all groups combined to obtain a
  candidate feature set.

Phase 2 (local, optional): for each group independently, fit ``local_step``
  restricted to the global candidates and record its selection. The final set
  is the *union* of per-group local selections that are also in the global set.

If ``pool_mode='pooled_only'`` Phase 2 is skipped entirely and only the global
  selection is used.

This fills the "pooled-then-prune" gap in py-tidymodels panel workflows: select
a global candidate set on all data combined, then optionally prune within each
group so that locally irrelevant features are removed.

Constraints on base steps
--------------------------
Both ``global_step`` and ``local_step`` (when provided) must expose:
- ``.prep(data, training=True)`` (recipe steps; ``data`` includes the outcome),
  ``.prep(X, y)`` or ``.prep(data)`` — the convention is read from the
  signature. Errors raised by the inner step propagate (as ``RuntimeError``
  naming the step and group); they are never turned into "keep every feature".
- ``.bake(X)``              — applies the learned selection.
- ``._selected_features`` / ``.selected_features`` — list of retained column
  names **after** ``prep()``; **OR** ``.columns_to_keep``.

A helper ``_get_step_selected()`` checks both attributes.

Notes
-----
- ``group_col`` is **preserved** in ``bake()`` output — downstream nested
  workflows still need it for grouping.
- Groups with fewer than 10 rows skip local pruning and retain all global
  candidates for that group.
- If the local union ends up empty (all groups below 10 rows, or all local
  steps select nothing), the fallback is the full global candidate list.
"""

from __future__ import annotations

import copy
import inspect
import warnings
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from py_recipes.selectors import resolve_selector

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _get_step_selected(step: Any) -> List[str]:
    """
    Extract the selected-feature list from a fitted step.

    Checks ``._selected_features`` first, then ``.selected_features`` (prepared
    dataclass steps such as ``PreparedStepVip`` / ``PreparedStepBoruta``), then
    ``.columns_to_keep`` (used by ``PreparedStepSelectCorr``).

    Raises
    ------
    AttributeError
        If neither attribute is present.
    """
    selected = getattr(step, "_selected_features", None)
    if selected is not None:
        return list(selected)
    # Prepared dataclass steps (PreparedStepVip, PreparedStepBoruta, ...)
    selected = getattr(step, "selected_features", None)
    if selected is not None and not callable(selected):
        return list(selected)
    keep = getattr(step, "columns_to_keep", None)
    if keep is not None:
        return list(keep)
    raise AttributeError(
        f"base_step {type(step).__name__!r} exposes neither '_selected_features' "
        "nor 'columns_to_keep' after prep().  Cannot extract selection."
    )


def _fit_step(step: Any, X: pd.DataFrame, y: pd.Series) -> Any:
    """
    Fit a deep-copy of *step* on (X, y) and return the fitted object.

    Chooses the calling convention from ``step.prep``'s signature:

    - Recipe steps, ``prep(data, training=True)``: called as
      ``prep(X, training=True)``. *X* already holds the outcome column, which
      the step locates through its own ``outcome`` attribute. (Passing ``y`` as
      the second positional argument used to hand a Series to ``training``;
      every built-in step then raised on ``if self.skip or not training``.)
    - Two-argument selectors, ``prep(X, y)``: called as ``prep(X, y)``.
    - One-argument selectors, ``prep(data)``: called as ``prep(X)``.

    Errors raised by the step propagate to the caller unchanged.

    Returns
    -------
    Any
        The fitted step object (may be the same instance mutated in-place or a
        new ``Prepared*`` object returned by ``prep()``).
    """
    fitted = copy.deepcopy(step)
    prep = getattr(fitted, "prep", None)
    if prep is None or not callable(prep):
        raise TypeError(f"base_step {type(step).__name__!r} has no callable prep() method.")

    try:
        params = list(inspect.signature(prep).parameters.values())
    except (TypeError, ValueError):
        params = []
    positional = [
        prm for prm in params if prm.kind in (prm.POSITIONAL_ONLY, prm.POSITIONAL_OR_KEYWORD)
    ]
    names = [prm.name for prm in positional]

    if "training" in names:
        result = prep(X, training=True)
    elif len(positional) >= 2:
        result = prep(X, y)
    else:
        result = prep(X)

    # Some steps return a new fitted object (two-object / dataclass replace pattern).
    if result is not None and result is not fitted:
        return result
    return fitted


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


class StepSelectGrouped:
    """
    Two-phase grouped feature selection for panel / hierarchical data.

    Phase 1 (global): runs ``global_step.prep(X_pooled, y_pooled)`` on all
    groups combined.

    Phase 2 (local, optional): for each group, runs ``local_step.prep(X_group,
    y_group)`` restricted to the global candidates.  Keeps the *union* of
    per-group selections.

    Final ``_selected_features`` = global candidates that survive local pruning
    (or just global candidates when ``local_step`` is ``None`` or
    ``pool_mode='pooled_only'``).

    Parameters
    ----------
    outcome : str
        Name of the target column.
    group_col : str
        Name of the panel / group identifier column.
    global_step : object
        Supervised feature-selection step for Phase 1.  Must expose
        ``prep(X, y)``, ``bake(X)``, and either ``_selected_features`` or
        ``columns_to_keep`` after ``prep()``.
    local_step : object or None
        Optional supervised step for per-group Phase 2 pruning.  Same interface
        requirements as ``global_step``.  Pass ``None`` to skip Phase 2.
    min_global_features : int
        Minimum features to retain from global selection (fallback when global
        step removes too many).  Default 3.
    min_local_features : int
        Minimum per-group features threshold; currently used as a semantic
        marker — any group returning fewer features than this will still
        contribute its (possibly empty) selection to the union.  Default 1.
    pool_mode : str
        ``'pooled_then_prune'`` (default): run both phases.
        ``'pooled_only'``: skip Phase 2 even when ``local_step`` is provided.
    columns : list of str or None
        Explicit candidate predictor columns.  ``None`` (default) uses all
        numeric columns excluding ``group_col`` and ``outcome``.
    skip : bool
        When ``True`` ``bake()`` passes data through unchanged.  Default False.
    id : str or None
        Optional unique step identifier.

    Attributes (set after ``prep()``)
    ------------------------------------
    _selected_features : list of str
        Final retained feature columns.
    _global_selected : list of str
        Phase 1 result (before local pruning).
    _group_selections : dict[str, list[str]]
        Per-group Phase 2 selections (empty dict when ``pooled_only``).
    _n_groups_processed : int
        Number of unique groups encountered during ``prep()``.
    _is_fitted : bool
        ``True`` after a successful call to ``prep()``.

    Examples
    --------
    >>> from py_recipes.steps.grouped_selection import StepSelectGrouped
    >>> from py_recipes.steps.feature_selection import StepSelectCorr
    >>> global_step = StepSelectCorr(outcome="sales", threshold=0.3,
    ...                              method="outcome")
    >>> step = StepSelectGrouped(
    ...     outcome="sales",
    ...     group_col="store_id",
    ...     global_step=global_step,
    ... )
    >>> step.prep(X_train, y_train)
    >>> X_selected = step.bake(X_test)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    def __init__(
        self,
        outcome: str,
        group_col: str,
        global_step: Any,
        local_step: Optional[Any] = None,
        min_global_features: int = 3,
        min_local_features: int = 1,
        pool_mode: str = "pooled_then_prune",
        columns: Optional[List[str]] = None,
        skip: bool = False,
        id: Optional[str] = None,
    ) -> None:
        if pool_mode not in ("pooled_then_prune", "pooled_only"):
            raise ValueError(
                f"pool_mode must be 'pooled_then_prune' or 'pooled_only'; " f"got {pool_mode!r}"
            )
        if min_global_features < 1:
            raise ValueError(f"min_global_features must be >= 1; got {min_global_features}")

        self.outcome = outcome
        self.group_col = group_col
        self.global_step = global_step
        self.local_step = local_step
        self.min_global_features = min_global_features
        self.min_local_features = min_local_features
        self.pool_mode = pool_mode
        self.columns = columns
        self.skip = skip
        self.id = id

        # Set after prep()
        self._selected_features: Optional[List[str]] = None
        self._global_selected: List[str] = []
        self._group_selections: Dict[str, List[str]] = {}
        self._n_groups_processed: int = 0
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_feat_cols(self, X: pd.DataFrame) -> List[str]:
        """Return candidate predictor column names."""
        if self.columns is not None:
            return [c for c in resolve_selector(self.columns, X) if c in X.columns]
        # All numeric columns, excluding group_col and outcome
        candidates = X.select_dtypes(include=[np.number]).columns.tolist()
        for exclude in (self.group_col, self.outcome):
            if exclude in candidates:
                candidates.remove(exclude)
        return candidates

    def _inject_outcome(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        """
        Return *X* with the outcome column added (so single-arg steps can
        locate it via ``self.outcome``).
        """
        df = X.copy()
        if self.outcome not in df.columns:
            df[self.outcome] = y.values if hasattr(y, "values") else list(y)
        return df

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectGrouped":
        """
        Fit the two-phase grouped selection.

        Parameters
        ----------
        data : pd.DataFrame
            Full DataFrame including the outcome column.  Must contain
            ``group_col``.
        training : bool
            Unused; present for recipe framework compatibility.

        Returns
        -------
        StepSelectGrouped
            ``self`` (mutated in-place).

        Raises
        ------
        KeyError
            If ``group_col`` is not present in *data*.
        """
        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectGrouped: outcome column '{self.outcome}' " "not found in data."
            )
        y = data[self.outcome]
        X = data

        # ---- Validate group_col ----
        if self.group_col not in X.columns:
            raise KeyError(
                f"StepSelectGrouped: group_col={self.group_col!r} not found in X. "
                f"Available columns: {list(X.columns)}"
            )

        # ---- Resolve candidate feature columns ----
        feat_cols = self._resolve_feat_cols(X)

        # ---- Reset state ----
        self._global_selected = []
        self._group_selections = {}
        self._n_groups_processed = 0

        # ---- Phase 1: global selection ----
        # Combine group_col and features (plus outcome for single-arg steps).
        X_global = X[feat_cols].copy()
        X_global_with_outcome = self._inject_outcome(X_global, y)

        try:
            fitted_global = _fit_step(self.global_step, X_global_with_outcome, y)
            global_candidates = _get_step_selected(fitted_global)
        except Exception as exc:
            # Never fall back to "keep every feature" here: that silently turns
            # the selection step into a no-op (the old behaviour for every
            # built-in step). Surface the inner step's own error instead.
            raise RuntimeError(
                f"StepSelectGrouped: global_step "
                f"{type(self.global_step).__name__} failed during prep(): "
                f"{type(exc).__name__}: {exc}"
            ) from exc
        # Filter to feat_cols only (some steps might return non-features)
        global_candidates = [c for c in global_candidates if c in feat_cols]

        # Fallback: ensure at least min_global_features are kept
        if len(global_candidates) < self.min_global_features:
            warnings.warn(
                f"StepSelectGrouped: global selection returned only "
                f"{len(global_candidates)} feature(s), fewer than "
                f"min_global_features={self.min_global_features}. "
                "Falling back to all candidate features.",
                UserWarning,
                stacklevel=2,
            )
            global_candidates = list(feat_cols)

        self._global_selected = list(global_candidates)

        # ---- Phase 2: local pruning (optional) ----
        groups = X[self.group_col].unique()
        self._n_groups_processed = len(groups)

        run_local = self.local_step is not None and self.pool_mode == "pooled_then_prune"

        if run_local:
            local_union: List[str] = []

            for g in groups:
                mask = X[self.group_col] == g
                X_g = X.loc[mask, global_candidates].copy()
                y_g = y[mask]

                # Skip pruning for small groups
                if len(X_g) < 10:
                    # Contribute all global candidates for this group
                    for f in global_candidates:
                        if f not in local_union:
                            local_union.append(f)
                    self._group_selections[str(g)] = list(global_candidates)
                    continue

                X_g_with_outcome = self._inject_outcome(X_g, y_g)
                try:
                    fitted_local = _fit_step(self.local_step, X_g_with_outcome, y_g)
                    group_selected = _get_step_selected(fitted_local)
                except Exception as exc:
                    raise RuntimeError(
                        f"StepSelectGrouped: local_step "
                        f"{type(self.local_step).__name__} failed during prep() "
                        f"for group {g!r}: {type(exc).__name__}: {exc}"
                    ) from exc
                # Restrict to global candidates
                group_selected = [f for f in group_selected if f in global_candidates]

                self._group_selections[str(g)] = group_selected
                for f in group_selected:
                    if f not in local_union:
                        local_union.append(f)

            # Final: global candidates that appear in the local union
            selected = [f for f in global_candidates if f in local_union]

            # Fallback: if union is empty, keep all global candidates
            if not selected:
                warnings.warn(
                    "StepSelectGrouped: local pruning produced an empty union. "
                    "Falling back to global candidates.",
                    UserWarning,
                    stacklevel=2,
                )
                selected = list(global_candidates)

            self._selected_features = selected

        else:
            # pooled_only — skip Phase 2
            self._selected_features = list(global_candidates)

        self._is_fitted = True
        return self

    def bake(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted grouped selection to *X*.

        Retains ``_selected_features`` plus ``group_col`` (needed by downstream
        nested workflows) and the outcome column if present.  All other feature
        columns are dropped.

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
        if self.skip:
            return X
        if not self._is_fitted or self._selected_features is None:
            raise NotFittedError(
                "This StepSelectGrouped instance has not been fitted yet. "
                "Call prep() before bake()."
            )

        result = X.copy()

        # Columns to always keep
        always_keep = set(self._selected_features)
        if self.group_col in result.columns:
            always_keep.add(self.group_col)
        if self.outcome in result.columns:
            always_keep.add(self.outcome)

        # Feature columns are all numeric columns excluding group_col and outcome
        feat_cols = self._resolve_feat_cols(result)

        # Drop feature columns that are not in _selected_features
        to_drop = [c for c in feat_cols if c not in always_keep and c in result.columns]
        if to_drop:
            result = result.drop(columns=to_drop)

        return result
