"""
SAGE (Shapley Additive Global importancE) feature selection for py-recipes.

StepSelectSAGE measures the Shapley value of *loss reduction* — how much the
model's expected loss decreases when feature i is included in a random
coalition.  Unlike mean-|SHAP| (which measures attribution magnitude), SAGE
answers "which features carry predictive value globally?"

Key properties:
- A regime-flipping feature has large mean-|SHAP| but near-zero SAGE value.
- SAGE satisfies Shapley efficiency: the sum of all SAGE values equals the
  total loss reduction of the full model.
- Background set B is sampled from the *purged training fold* (last
  ``embargo_rows`` rows excluded) to respect temporal ordering and avoid
  look-ahead bias.

Package: ``sage-importance`` (pip install sage-importance), imported as
``import sage``.

Key API used:
    sage.MarginalImputer(model, X_background)
    sage.PermutationEstimator(imputer, loss)
    values = estimator(X_test, y_test, n_permutations=512)
    # values.values  → numpy array (n_features,)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(eq=False)
class StepSelectSAGE:
    """
    Feature selection using SAGE (Shapley Additive Global importancE).

    SAGE measures each feature's contribution to the model's total loss
    reduction, computed as Shapley values over coalitions drawn from a
    purged training-fold background.

    Args:
        outcome:
            Name of the outcome (target) column.
        estimator:
            A fitted or unfitted sklearn-compatible model.  **Required** —
            must be supplied at construction time.  The model is used as-is
            (already fitted or re-fitted inside ``prep()``).
        loss:
            Loss function passed to ``sage.PermutationEstimator``.  One of
            ``'mse'``, ``'cross_entropy'``, ``'accuracy'`` (default
            ``'mse'``).
        n_background:
            Number of rows sampled from the purged training fold to build
            the ``MarginalImputer`` background dataset (default 256).
        embargo_rows:
            Rows to drop from the *end* of the training data before
            sampling the background, matching the CV embargo horizon
            (default 0).
        threshold:
            Minimum SAGE value required to retain a feature.  Ignored when
            ``top_n`` is set (default 0.0).
        top_n:
            Keep the top N features by SAGE value, overriding ``threshold``
            (default ``None``).
        feature_groups:
            Optional mapping of ``{group_name: [col1, col2, ...]}``.  When
            supplied, SAGE values are *summed* within each group and the
            threshold/top_n decision is made at the group level.  All
            columns belonging to a selected group are kept.
        n_permutations:
            Convergence budget passed to the SAGE estimator (default 512).
        random_state:
            Random seed for background sampling (default ``None``).
        skip:
            If ``True``, ``prep()`` is a no-op and ``bake()`` returns data
            unchanged (default ``False``).
        id:
            Optional identifier string for this step.

    Attributes set after ``prep()``:
        _selected_features : list[str]
            Column names retained after selection.
        _sage_values : dict[str, float]
            Mapping of feature (or group) name → SAGE value.
        _is_prepared : bool
            ``True`` once ``prep()`` has completed successfully.

    Examples:
        >>> from sklearn.ensemble import RandomForestRegressor
        >>> step = StepSelectSAGE(
        ...     outcome='y',
        ...     estimator=RandomForestRegressor(n_estimators=50, random_state=0),
        ...     top_n=5,
        ...     n_permutations=128,
        ...     random_state=0,
        ... )
        >>> prepared = step.prep(train_data)
        >>> X_selected = prepared.bake(test_data)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    estimator: Any = None
    loss: str = "mse"
    n_background: int = 256
    embargo_rows: int = 0
    threshold: float = 0.0
    top_n: Optional[int] = None
    feature_groups: Optional[Dict[str, List[str]]] = None
    n_permutations: int = 512
    random_state: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    # ------------------------------------------------------------------
    # Prepared state (init=False — set only by prep())
    # ------------------------------------------------------------------
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _sage_values: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        _valid_losses = ("mse", "cross_entropy", "accuracy")
        if self.loss not in _valid_losses:
            raise ValueError(
                f"StepSelectSAGE: loss must be one of {_valid_losses}; " f"got {self.loss!r}"
            )
        if self.n_background < 1:
            raise ValueError(
                f"StepSelectSAGE: n_background must be >= 1; " f"got {self.n_background}"
            )
        if self.embargo_rows < 0:
            raise ValueError(
                f"StepSelectSAGE: embargo_rows must be >= 0; " f"got {self.embargo_rows}"
            )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_feature_cols(self, data: pd.DataFrame) -> List[str]:
        """Return numeric predictor column names (exclude outcome + datetime)."""
        candidates = [c for c in data.columns if c != self.outcome]
        candidates = [c for c in candidates if not pd.api.types.is_datetime64_any_dtype(data[c])]
        return data[candidates].select_dtypes(include=[np.number]).columns.tolist()

    def _build_background(
        self,
        X_train: pd.DataFrame,
        feature_cols: List[str],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Sample a background array from the purged training fold.

        Applies embargo by dropping the last ``embargo_rows`` rows before
        sampling.
        """
        n_drop = max(0, self.embargo_rows)
        if n_drop >= len(X_train):
            warnings.warn(
                "StepSelectSAGE: embargo_rows >= training fold size; "
                "using full training fold as background pool.",
                UserWarning,
                stacklevel=4,
            )
            pool = X_train
        else:
            pool = X_train.iloc[: len(X_train) - n_drop]

        n_sample = min(self.n_background, len(pool))
        bg_idx = rng.choice(len(pool), size=n_sample, replace=False)
        return pool.iloc[sorted(bg_idx)][feature_cols].values

    def _compute_sage(
        self,
        X_bg: np.ndarray,
        X_feat: np.ndarray,
        y_arr: np.ndarray,
    ) -> np.ndarray:
        """
        Build the SAGE imputer + estimator and run the permutation sweep.

        Returns a 1-D array of SAGE values (one per feature column).
        """
        try:
            import sage  # noqa: PLC0415 — lazy import intentional
        except ImportError:
            raise ImportError(
                "The 'sage-importance' library is required for StepSelectSAGE. "
                "Install with: pip install sage-importance"
            )

        imputer = sage.MarginalImputer(self.estimator, X_bg)
        estimator = sage.PermutationEstimator(imputer, loss=self.loss)
        values = estimator(X_feat, y_arr, n_permutations=self.n_permutations)
        return np.asarray(values.values)

    def _apply_group_sage(
        self,
        feature_cols: List[str],
        raw_values: np.ndarray,
    ) -> Dict[str, float]:
        """
        When ``feature_groups`` is set, sum SAGE values within each group and
        return a dict keyed by group name.  Features not in any group are
        treated as their own singleton group.
        """
        # Build column-to-group mapping
        col_to_group: Dict[str, str] = {}
        for grp, cols in self.feature_groups.items():  # type: ignore[union-attr]
            for c in cols:
                col_to_group[c] = grp

        group_values: Dict[str, float] = {}
        for col, val in zip(feature_cols, raw_values):
            grp = col_to_group.get(col, col)
            group_values[grp] = group_values.get(grp, 0.0) + float(val)
        return group_values

    def _select_from_scores(
        self,
        names: List[str],
        scores: Dict[str, float],
    ) -> List[str]:
        """
        Apply top_n or threshold selection to a dict of {name: score} and
        return the list of selected names.

        Falls back to the single best feature if nothing meets the threshold.
        """
        sorted_names = sorted(names, key=lambda n: scores.get(n, 0.0), reverse=True)
        if self.top_n is not None:
            k = max(1, min(int(self.top_n), len(sorted_names)))
            return sorted_names[:k]

        selected = [n for n in sorted_names if scores.get(n, 0.0) > self.threshold]
        if not selected:
            best = sorted_names[0] if sorted_names else None
            if best is not None:
                warnings.warn(
                    f"StepSelectSAGE: no features exceeded threshold={self.threshold}. "
                    f"Keeping the single best feature ({best!r}).",
                    UserWarning,
                    stacklevel=3,
                )
                return [best]
        return selected

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectSAGE":
        """
        Fit the step: compute SAGE values on the supplied data and select
        features.

        Args:
            data:     DataFrame containing both predictors and outcome.
            training: When ``False`` (or ``self.skip`` is ``True``), returns
                      ``self`` unchanged.

        Returns:
            A new ``StepSelectSAGE`` instance with ``_selected_features``,
            ``_sage_values``, and ``_is_prepared`` populated.
        """
        if self.skip or not training:
            return self

        if self.estimator is None:
            raise ValueError(
                "StepSelectSAGE: estimator is required — pass an sklearn-compatible "
                "model to the 'estimator' parameter."
            )

        if self.outcome not in data.columns:
            raise ValueError(f"StepSelectSAGE: outcome column '{self.outcome}' not found in data.")

        feature_cols = self._resolve_feature_cols(data)
        if not feature_cols:
            raise ValueError("StepSelectSAGE: no numeric predictor columns found in data.")

        rng = np.random.default_rng(self.random_state)

        y = data[self.outcome]
        X_feat_df = data[feature_cols].reset_index(drop=True)
        y_arr = y.reset_index(drop=True).values if hasattr(y, "reset_index") else np.asarray(y)

        # Build purged background from training portion
        X_train = data[feature_cols].reset_index(drop=True)
        X_bg = self._build_background(X_train, feature_cols, rng)

        # Compute SAGE values
        sage_raw = self._compute_sage(X_bg, X_feat_df.values, y_arr)

        # Compute SAGE dict (feature level)
        feature_sage: Dict[str, float] = {col: float(v) for col, v in zip(feature_cols, sage_raw)}

        # Apply grouped aggregation if requested
        if self.feature_groups is not None:
            group_sage = self._apply_group_sage(feature_cols, sage_raw)
            # Select groups
            group_names = list(group_sage.keys())
            selected_groups = self._select_from_scores(group_names, group_sage)
            # Map back to individual feature columns
            all_group_cols: Dict[str, List[str]] = {}
            for grp, cols in self.feature_groups.items():
                all_group_cols[grp] = [c for c in cols if c in feature_cols]
            # Singleton groups (not explicitly listed)
            for col in feature_cols:
                found_in_group = any(col in cols for cols in self.feature_groups.values())
                if not found_in_group:
                    all_group_cols[col] = [col]

            selected_features: List[str] = []
            for grp in selected_groups:
                selected_features.extend(
                    all_group_cols.get(grp, [grp] if grp in feature_cols else [])
                )
            # Deduplicate, preserving order
            seen: set = set()
            deduped: List[str] = []
            for col in selected_features:
                if col not in seen:
                    seen.add(col)
                    deduped.append(col)
            selected_features = deduped
            sage_values_out = group_sage
        else:
            selected_features = self._select_from_scores(feature_cols, feature_sage)
            sage_values_out = feature_sage

        # Guarantee at least one feature is retained
        if not selected_features and feature_cols:
            selected_features = [feature_cols[0]]
            warnings.warn(
                "StepSelectSAGE: selection produced an empty list; "
                f"keeping '{feature_cols[0]}' as fallback.",
                UserWarning,
                stacklevel=2,
            )

        # Build new prepared instance via replace() — never mutates self
        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._sage_values = sage_values_out
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame, training: bool = False) -> pd.DataFrame:
        """
        Apply feature selection: keep outcome column and selected features.

        Non-numeric columns (other than datetime) are also retained so that
        date/group columns survive the step.

        Args:
            data:     DataFrame to filter.
            training: Unused; present for interface consistency.

        Returns:
            A copy of *data* with only selected columns retained.
        """
        if not self._is_prepared or self.skip:
            return data.copy()

        # Always keep the outcome
        cols_to_keep: List[str] = []
        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        # Keep selected features that are present
        for col in self._selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        # Also retain non-numeric, non-datetime columns (e.g. group IDs, date cols)
        for col in data.columns:
            if col in cols_to_keep:
                continue
            if not pd.api.types.is_numeric_dtype(data[col]):
                cols_to_keep.append(col)

        present = [c for c in cols_to_keep if c in data.columns]
        return data[present].copy()
