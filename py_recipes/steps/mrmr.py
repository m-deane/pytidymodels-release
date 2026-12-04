"""
Minimum Redundancy Maximum Relevance (MRMR) feature selection.

Selects features that are both relevant to the target AND decorrelated
from each other, providing a better feature subset than relevance-only
or redundancy-only approaches.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Literal
import pandas as pd
import numpy as np


@dataclass
class StepMRMR:
    """
    Minimum Redundancy Maximum Relevance feature selection.

    Selects features that maximize relevance to the target while minimizing
    redundancy (inter-feature correlation). This jointly optimizes what
    step_filter_mutual_info (relevance only) and step_corr (redundancy only)
    do separately.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable (supervised step)
    columns : list of str or selector, optional
        Candidate columns. Default: all numeric predictors.
    n_features : int or float, default=10
        Number of features to select. If float in (0,1), interpreted as fraction.
    relevance_method : str, default='f_regression'
        Method for computing feature-target relevance:
        'f_regression' (F-statistic), 'mutual_info' (mutual information),
        'correlation' (absolute Pearson correlation)
    redundancy_method : str, default='correlation'
        Method for computing feature-feature redundancy:
        'correlation' (absolute Pearson), 'mutual_info'
    scheme : str, default='MID'
        MRMR scoring scheme: 'MID' (relevance - redundancy),
        'MIQ' (relevance / redundancy)
    ts_mode : bool, default=False
        When True, uses partial cross-autocorrelation (PACF-based) relevance
        scoring instead of the standard relevance method.  Both the feature
        and target series are first-differenced to remove unit-root
        autocorrelation; the absolute Pearson correlation of the differenced
        series at lag 0 is used as the relevance score.  This prevents
        trend- or seasonality-driven autocorrelation from inflating relevance
        scores for spuriously-correlated features.  Redundancy scoring is
        unchanged.  When False (default) the existing relevance path is used.
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_mrmr(
    ...     outcome='target',
    ...     n_features=5,
    ...     relevance_method='f_regression',
    ...     scheme='MID'
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    n_features: Union[int, float] = 10
    relevance_method: Literal["f_regression", "mutual_info", "correlation"] = "f_regression"
    redundancy_method: Literal["correlation", "mutual_info"] = "correlation"
    scheme: Literal["MID", "MIQ"] = "MID"
    ts_mode: bool = False
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _feature_scores: dict = field(default_factory=dict, init=False, repr=False)
    _all_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _non_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if isinstance(self.n_features, float):
            if not (0.0 < self.n_features < 1.0):
                raise ValueError(
                    f"When n_features is float, it must be in (0, 1), " f"got {self.n_features}"
                )
        elif isinstance(self.n_features, int):
            if self.n_features < 1:
                raise ValueError(f"n_features must be >= 1, got {self.n_features}")
        else:
            raise TypeError(f"n_features must be int or float, got {type(self.n_features)}")

        valid_relevance = ("f_regression", "mutual_info", "correlation")
        if self.relevance_method not in valid_relevance:
            raise ValueError(
                f"relevance_method must be one of {valid_relevance}, "
                f"got '{self.relevance_method}'"
            )

        valid_redundancy = ("correlation", "mutual_info")
        if self.redundancy_method not in valid_redundancy:
            raise ValueError(
                f"redundancy_method must be one of {valid_redundancy}, "
                f"got '{self.redundancy_method}'"
            )

        valid_schemes = ("MID", "MIQ")
        if self.scheme not in valid_schemes:
            raise ValueError(f"scheme must be one of {valid_schemes}, got '{self.scheme}'")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare step by selecting features using MRMR algorithm.

        Parameters
        ----------
        data : DataFrame
            Training data
        training : bool
            Whether this is training data

        Returns
        -------
        self
            Prepared step with selected features stored
        """
        if self.skip:
            return self
        if not training:
            # H-R1: prep(training=False) on an unprepared step is a contract
            # violation — bake would silently pass-through the full feature
            # set and skip the mRMR selection entirely.
            if not getattr(self, "_is_prepared", False):
                raise RuntimeError(
                    "prep(training=False) called on unprepared StepMRMR — "
                    "call prep(training=True) first."
                )
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data columns")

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
            raise ValueError("No candidate columns found for MRMR selection")

        # Non-candidate columns (will be kept regardless)
        non_candidate_cols = [
            c for c in data.columns if c not in candidate_cols and c != self.outcome
        ]

        # Determine number of features to select
        if isinstance(self.n_features, float):
            k = max(1, int(len(candidate_cols) * self.n_features))
        else:
            k = min(self.n_features, len(candidate_cols))

        # Drop rows with NaN in candidate columns or outcome
        subset_cols = candidate_cols + [self.outcome]
        clean_data = data[subset_cols].dropna()

        if len(clean_data) < 3:
            raise ValueError("Not enough non-NaN observations for MRMR selection")

        X = clean_data[candidate_cols]
        y = clean_data[self.outcome]

        # 1. Compute relevance scores
        if self.ts_mode:
            relevance = self._compute_ts_relevance(X, y)
        else:
            relevance = self._compute_relevance(X, y)

        # 2. Greedy forward selection
        selected, scores = self._greedy_select(X, y, relevance, k)

        # Create prepared instance
        prepared = replace(self)
        prepared._selected_features = selected
        prepared._feature_scores = scores
        prepared._all_candidate_columns = candidate_cols
        prepared._non_candidate_columns = non_candidate_cols
        prepared._is_prepared = True

        return prepared

    def _compute_relevance(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Compute relevance scores for each feature.

        Returns dict mapping feature name to relevance score.
        """
        relevance = {}

        if self.relevance_method == "f_regression":
            from sklearn.feature_selection import f_regression

            f_scores, _ = f_regression(X.values, y.values)
            for i, col in enumerate(X.columns):
                # Replace NaN/Inf f-scores with 0
                score = f_scores[i]
                if np.isnan(score) or np.isinf(score):
                    score = 0.0
                relevance[col] = score

        elif self.relevance_method == "mutual_info":
            from sklearn.feature_selection import mutual_info_regression

            mi_scores = mutual_info_regression(X.values, y.values, random_state=42)
            for i, col in enumerate(X.columns):
                relevance[col] = mi_scores[i]

        elif self.relevance_method == "correlation":
            for col in X.columns:
                corr = abs(X[col].corr(y))
                relevance[col] = corr if not np.isnan(corr) else 0.0

        # Normalize relevance scores to [0, 1]
        max_rel = max(relevance.values()) if relevance else 1.0
        if max_rel > 0:
            relevance = {k: v / max_rel for k, v in relevance.items()}

        return relevance

    def _compute_ts_relevance(self, X: pd.DataFrame, y: pd.Series) -> dict:
        """
        Compute relevance scores using PACF-based (partial cross-autocorrelation)
        relevance for time series data.

        Both each feature column and the target series are first-differenced to
        remove unit-root autocorrelation (shared trend / seasonality).  The
        relevance score for each feature is the absolute Pearson correlation
        between the differenced feature and the differenced target at lag 0.

        This avoids inflating relevance scores for features that are
        spuriously correlated with the target purely because both share the
        same trend or seasonal pattern.

        Parameters
        ----------
        X : DataFrame of shape (n_samples, n_features)
            Candidate feature matrix (already cleaned of NaN rows).
        y : Series of length n_samples
            Target series.

        Returns
        -------
        dict mapping feature name to relevance score in [0, 1]
        """
        # First-difference the target
        y_diff = y.diff().dropna()

        relevance = {}
        for col in X.columns:
            x_diff = X[col].diff().dropna()

            # Align on common index after both dropna operations
            common_idx = x_diff.index.intersection(y_diff.index)
            if len(common_idx) < 2:
                # Too few observations after differencing — assign zero score
                relevance[col] = 0.0
                continue

            corr = abs(x_diff.loc[common_idx].corr(y_diff.loc[common_idx]))
            relevance[col] = corr if not np.isnan(corr) else 0.0

        # Normalize relevance scores to [0, 1]
        max_rel = max(relevance.values()) if relevance else 1.0
        if max_rel > 0:
            relevance = {k: v / max_rel for k, v in relevance.items()}

        return relevance

    def _precompute_redundancy_matrix(self, X: pd.DataFrame) -> np.ndarray:
        """
        Precompute the full pairwise redundancy matrix for all candidate features.

        Returns a 2-D numpy array of shape (n_features, n_features) where entry
        [i, j] is the redundancy score between features i and j.  Computing
        this once before the greedy selection loop avoids O(k²) repeated column
        pair computations inside the loop.

        Parameters
        ----------
        X : DataFrame of shape (n_samples, n_features)

        Returns
        -------
        redundancy_matrix : np.ndarray of shape (n_features, n_features)
        """
        n_features = len(X.columns)

        if self.redundancy_method == "correlation":
            # pd.DataFrame.corr() computes the full matrix in one vectorised
            # pass — far cheaper than n² individual .corr() calls.
            corr_matrix = X.corr().values  # shape (n_features, n_features)
            # Take absolute value; replace NaN (e.g. constant columns) with 0
            redundancy_matrix = np.abs(corr_matrix)
            redundancy_matrix = np.where(np.isnan(redundancy_matrix), 0.0, redundancy_matrix)
            return redundancy_matrix

        elif self.redundancy_method == "mutual_info":
            from sklearn.feature_selection import mutual_info_regression

            redundancy_matrix = np.zeros((n_features, n_features))
            X_values = X.values
            for i in range(n_features):
                x_i = X_values[:, i].reshape(-1, 1)
                # MI is symmetric so we can compute upper triangle only,
                # but sklearn is fast enough for modest feature counts.
                mi = mutual_info_regression(x_i, X_values[:, i], random_state=42)
                for j in range(n_features):
                    if i == j:
                        redundancy_matrix[i, j] = 0.0
                    elif j > i:
                        mi_ij = mutual_info_regression(x_i, X_values[:, j], random_state=42)
                        redundancy_matrix[i, j] = mi_ij[0]
                        redundancy_matrix[j, i] = mi_ij[0]
            return redundancy_matrix

        # Fallback: zero matrix (no redundancy)
        return np.zeros((n_features, n_features))

    def _greedy_select(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        relevance: dict,
        k: int,
    ) -> tuple:
        """
        Greedy forward selection using MRMR criterion.

        The full feature-feature redundancy matrix is precomputed once before
        the selection loop starts, then individual entries are looked up by
        index inside the loop (O(1) per lookup instead of re-computing pairwise
        correlations on each iteration).

        Returns
        -------
        selected : list of str
            Selected feature names in order
        scores : dict
            Feature name -> MRMR score mapping
        """
        cols = list(X.columns)
        col_index = {col: i for i, col in enumerate(cols)}

        remaining = list(cols)
        selected: List[str] = []
        scores = {}

        if len(remaining) == 0:
            return selected, scores

        # --- Precompute redundancy matrix (all pairwise, outside the loop) ---
        redundancy_matrix = self._precompute_redundancy_matrix(X)

        # First feature: highest relevance (no redundancy term yet)
        best_first = max(remaining, key=lambda f: relevance.get(f, 0))
        selected.append(best_first)
        remaining.remove(best_first)
        scores[best_first] = relevance.get(best_first, 0)

        # Iteratively select remaining features
        for _ in range(k - 1):
            if len(remaining) == 0:
                break

            best_score = -np.inf
            best_feat = None

            # Indices of already-selected features (for matrix lookup)
            selected_indices = [col_index[s] for s in selected]

            for feat in remaining:
                rel = relevance.get(feat, 0)
                fi = col_index[feat]

                # Mean redundancy between feat and all already-selected features
                # using precomputed matrix — O(|selected|) lookups, no re-computation
                if len(selected_indices) > 0:
                    red = float(np.mean(redundancy_matrix[fi, selected_indices]))
                else:
                    red = 0.0

                if self.scheme == "MID":
                    score = rel - red
                else:  # MIQ
                    score = rel / (red + 1e-10)

                if score > best_score:
                    best_score = score
                    best_feat = feat

            if best_feat is not None:
                selected.append(best_feat)
                remaining.remove(best_feat)
                scores[best_feat] = best_score

        return selected, scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature selection to data.

        Keeps only selected features plus any non-candidate columns
        (e.g., datetime, outcome).

        Parameters
        ----------
        data : DataFrame
            Data to transform

        Returns
        -------
        DataFrame
            Data with only selected features
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        # Keep: selected features + non-candidate columns + outcome (if
        # present) + catch-all for columns added by upstream bake steps
        # between prep and this bake (they weren't known at prep-time, so
        # they aren't in _all_candidate_columns — don't silently drop them).
        keep_cols = []
        for col in data.columns:
            if col in self._selected_features:
                keep_cols.append(col)
            elif col in self._non_candidate_columns:
                keep_cols.append(col)
            elif col == self.outcome:
                keep_cols.append(col)
            elif col not in self._all_candidate_columns:
                # H-R5: appeared after prep (e.g. via a prior step_lag or
                # feature-engineering step's bake); preserve it.
                keep_cols.append(col)

        return data[keep_cols].copy()

    def get_selected_features(self) -> List[str]:
        """
        Get the list of selected features in order of selection.

        Returns
        -------
        list of str
            Selected feature names
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing selected features")
        return list(self._selected_features)

    def get_feature_scores(self) -> dict:
        """
        Get MRMR scores for selected features.

        Returns
        -------
        dict
            Feature name -> MRMR score mapping
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing feature scores")
        return dict(self._feature_scores)
