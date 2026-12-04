"""
Sparse Group LASSO feature selection.

Combines group-level and individual-level sparsity: entire groups can be
zeroed out (group LASSO) while within surviving groups, individual features
can also be zeroed out (individual LASSO). This is useful for structured
feature sets like lag groups, dummy variable groups, or interaction groups.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Dict, Callable
import pandas as pd
import numpy as np

try:
    from asgl import Regressor as _AsglRegressor

    ASGL_AVAILABLE = True
except ImportError:
    ASGL_AVAILABLE = False


def _auto_group_columns(columns: List[str]) -> np.ndarray:
    """
    Auto-detect group structure from column name patterns.

    Rules (applied in priority order):
    1. ``_lag_`` separator: ``sales_lag_1``, ``sales_lag_7``  → group by
       prefix before ``_lag_``
    2. ``__`` separator (dummy encoding): ``cat__a``, ``cat__b`` → group by
       prefix before ``__``
    3. Repeated ``_`` prefix: ``x1_1``, ``x1_2``, ``x2_1`` → group by
       prefix before the last ``_``, only when the same prefix appears more
       than once
    4. Fallback: all features in group 0 (equivalent to Lasso)

    Parameters
    ----------
    columns : list of str
        Column names to group.

    Returns
    -------
    np.ndarray of int
        Integer group IDs, one per column (0-indexed).
    """
    n = len(columns)

    # Rule 1: _lag_ pattern
    lag_prefixes = {}
    for col in columns:
        if "_lag_" in col:
            prefix = col.split("_lag_")[0]
            lag_prefixes[col] = prefix

    if len(lag_prefixes) == len(columns):
        # All columns matched lag pattern
        unique_prefixes = sorted(set(lag_prefixes.values()))
        prefix_to_id = {p: i for i, p in enumerate(unique_prefixes)}
        return np.array([prefix_to_id[lag_prefixes[c]] for c in columns], dtype=int)

    # Rule 2: __ pattern (dummy variables)
    dummy_prefixes = {}
    for col in columns:
        if "__" in col:
            prefix = col.split("__")[0]
            dummy_prefixes[col] = prefix

    if len(dummy_prefixes) > 1:
        # At least some columns have __ pattern; assign groups
        unique_prefixes = sorted(set(dummy_prefixes.values()))
        prefix_to_id = {p: i for i, p in enumerate(unique_prefixes)}
        next_id = len(unique_prefixes)
        groups = []
        for col in columns:
            if col in dummy_prefixes:
                groups.append(prefix_to_id[dummy_prefixes[col]])
            else:
                groups.append(next_id)
                next_id += 1
        # If only 1 unique non-dummy group, merge them
        # Renumber so dummy non-members share a single group ID
        dummy_member_ids = set(prefix_to_id.values())
        non_dummy_cols = [c for c in columns if c not in dummy_prefixes]
        if len(non_dummy_cols) > 0:
            # All non-dummy features share one group id = next unique id
            non_dummy_group_id = len(unique_prefixes)
            final_groups = []
            for col in columns:
                if col in dummy_prefixes:
                    final_groups.append(prefix_to_id[dummy_prefixes[col]])
                else:
                    final_groups.append(non_dummy_group_id)
            return np.array(final_groups, dtype=int)
        return np.array(groups, dtype=int)

    # Rule 3: repeated _ prefix pattern
    underscore_prefixes: Dict[str, str] = {}
    for col in columns:
        if "_" in col:
            prefix = col.rsplit("_", 1)[0]
            underscore_prefixes[col] = prefix

    if underscore_prefixes:
        from collections import Counter

        prefix_counts = Counter(underscore_prefixes.values())
        repeated_prefixes = {p for p, cnt in prefix_counts.items() if cnt > 1}

        if repeated_prefixes:
            sorted_repeated = sorted(repeated_prefixes)
            prefix_to_id = {p: i for i, p in enumerate(sorted_repeated)}
            next_id = len(repeated_prefixes)
            groups = []
            for col in columns:
                prefix = underscore_prefixes.get(col)
                if prefix in repeated_prefixes:
                    groups.append(prefix_to_id[prefix])
                else:
                    groups.append(next_id)
                    next_id += 1
            return np.array(groups, dtype=int)

    # Rule 4: fallback — all in group 0
    return np.zeros(n, dtype=int)


@dataclass
class StepSelectSGL:
    """
    Sparse Group LASSO feature selection.

    Uses the Sparse Group LASSO (SGL) penalty to jointly select groups of
    features and individual features within those groups.  The SGL penalty
    interpolates between Group LASSO (all-or-nothing group selection) and
    LASSO (individual sparsity) via the ``l1_ratio`` parameter.

    Typical use-cases:
    - Lag groups from time-series features (``sales_lag_1``, ``sales_lag_7``)
    - Dummy variable groups from one-hot encoding (``cat__a``, ``cat__b``)
    - Interaction or polynomial groups

    Parameters
    ----------
    outcome : str
        Outcome variable name (supervised step, required).
    columns : list of str, str, callable, or None
        Columns to consider for selection.  Default (None) = all numeric
        predictors excluding the outcome.
    groups : list of int, dict {col_name: group_id}, or None
        Group assignment for each column.

        - ``list``: ``groups[i]`` is the integer group ID for column *i*
          (same order as resolved columns, 0-indexed).
        - ``dict``: explicit mapping ``{column_name: group_id}``.
        - ``None`` (default): auto-detect from column name patterns.
    alpha : float
        Regularization strength (default 0.05).  Larger = more sparsity.
        Passed as ``lambda1`` to ``asgl.Regressor``.
    l1_ratio : float
        Balance between individual and group sparsity (default 0.5).
        0 = pure Group LASSO, 1 = pure LASSO, 0.5 = Sparse Group LASSO.
        Passed as ``alpha`` to ``asgl.Regressor``.
    penalization : str
        One of ``"sgl"`` (default), ``"gl"``, or ``"lasso"``.
    model_type : str
        ``"lm"`` (default) for regression or ``"logit"`` for classification.
    max_iter : int
        Not directly used by asgl (included for API consistency and future
        use with custom solvers).
    role : str
        Column role for the recipe (default ``"predictor"``).
    skip : bool
        Skip this step during ``bake()`` (default False).
    id : str or None
        Optional unique identifier for the step.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe().step_select_sgl(outcome='target', alpha=0.05)
    >>> prepped = rec.prep(data)
    >>> baked = prepped.bake(data)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    groups: Union[None, List[int], Dict[str, int]] = None
    alpha: float = 0.05
    l1_ratio: float = 0.5
    penalization: str = "sgl"
    model_type: str = "lm"
    max_iter: int = 500
    role: str = "predictor"
    skip: bool = False
    id: Optional[str] = None

    # Prepared state — not part of __init__
    selected_features_: List[str] = field(default_factory=list, init=False, repr=False)
    group_mapping_: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    coef_: np.ndarray = field(default_factory=lambda: np.array([]), init=False, repr=False)
    _all_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _non_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        valid_pen = ("sgl", "gl", "lasso")
        if self.penalization not in valid_pen:
            raise ValueError(
                f"penalization must be one of {valid_pen}, " f"got '{self.penalization}'"
            )

        valid_model = ("lm", "logit")
        if self.model_type not in valid_model:
            raise ValueError(
                f"model_type must be one of {valid_model}, " f"got '{self.model_type}'"
            )

        if not 0.0 <= self.alpha:
            raise ValueError(f"alpha must be >= 0.0, got {self.alpha}")

        if not 0.0 <= self.l1_ratio <= 1.0:
            raise ValueError(f"l1_ratio must be in [0, 1], got {self.l1_ratio}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _resolve_columns(self, data: pd.DataFrame) -> tuple:
        """
        Return (candidate_cols, non_candidate_cols).

        candidate_cols  : list of str to pass to SGL
        non_candidate_cols : all other columns (kept verbatim in bake)
        """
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
            resolved = resolve_selector(self.columns, data)
            candidate_cols = [
                c for c in resolved if c != self.outcome and pd.api.types.is_numeric_dtype(data[c])
            ]
        else:
            candidate_cols = [c for c in list(self.columns) if c != self.outcome]

        non_candidate_cols = [
            c for c in data.columns if c not in candidate_cols and c != self.outcome
        ]

        return candidate_cols, non_candidate_cols

    def _build_group_array(self, candidate_cols: List[str]) -> np.ndarray:
        """
        Build integer group array for asgl.

        Returns
        -------
        np.ndarray of int, shape (n_features,)
        """
        n = len(candidate_cols)

        if self.groups is None:
            return _auto_group_columns(candidate_cols)

        if isinstance(self.groups, list):
            if len(self.groups) != n:
                raise ValueError(
                    f"groups list has length {len(self.groups)} but "
                    f"there are {n} candidate columns."
                )
            return np.array(self.groups, dtype=int)

        if isinstance(self.groups, dict):
            group_array = np.zeros(n, dtype=int)
            for i, col in enumerate(candidate_cols):
                if col in self.groups:
                    group_array[i] = int(self.groups[col])
            return group_array

        raise TypeError(f"groups must be None, list, or dict; got {type(self.groups)}")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare step by fitting the SGL model and selecting features.

        Parameters
        ----------
        data : DataFrame
            Training data.
        training : bool
            Whether this is the training phase.

        Returns
        -------
        self (new prepared instance)
        """
        if self.skip or not training:
            return self

        if not ASGL_AVAILABLE:
            raise ImportError("asgl not installed. Install with: pip install asgl")

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data columns.")

        candidate_cols, non_candidate_cols = self._resolve_columns(data)

        if len(candidate_cols) == 0:
            raise ValueError("No candidate columns found for step_select_sgl.")

        # Build group array
        group_array = self._build_group_array(candidate_cols)
        group_mapping = {col: int(group_array[i]) for i, col in enumerate(candidate_cols)}

        # Drop rows with NaN in relevant columns
        subset = candidate_cols + [self.outcome]
        clean = data[subset].dropna()

        if len(clean) < max(3, len(candidate_cols) + 1):
            import warnings

            warnings.warn(
                "step_select_sgl: very few clean observations; " "results may be unreliable."
            )

        if len(clean) == 0:
            raise ValueError("No non-NaN observations for step_select_sgl.")

        X_np = clean[candidate_cols].to_numpy(dtype=float)
        y_np = clean[self.outcome].to_numpy(dtype=float)

        # Fit asgl
        reg = _AsglRegressor(
            model=self.model_type,
            penalization=self.penalization,
            lambda1=self.alpha,
            alpha=self.l1_ratio,
        )

        # sgl and gl require group_index; lasso does not
        if self.penalization in ("sgl", "gl"):
            reg.fit(X_np, y_np, group_index=group_array)
        else:
            reg.fit(X_np, y_np)

        coef = reg.coef_  # shape (n_features,)

        # Select features with non-zero coefficients
        tol = 1e-10
        selected_mask = np.abs(coef) > tol

        # Edge-case: nothing selected — keep top feature per group,
        # or overall top if all coefficients are exactly zero
        if not selected_mask.any():
            abs_coef = np.abs(coef)
            if abs_coef.max() == 0.0:
                # All exactly zero — keep the feature with highest abs_coef
                # after a lighter-penalty refit to get ranking
                reg_light = _AsglRegressor(
                    model=self.model_type,
                    penalization="lasso",
                    lambda1=1e-8,
                    alpha=self.l1_ratio,
                )
                reg_light.fit(X_np, y_np)
                abs_coef = np.abs(reg_light.coef_)

            unique_groups = np.unique(group_array)
            best_per_group = []
            for gid in unique_groups:
                mask_g = group_array == gid
                idx_in_group = np.where(mask_g)[0]
                best_in_group = idx_in_group[np.argmax(abs_coef[mask_g])]
                best_per_group.append(best_in_group)

            selected_mask = np.zeros(len(candidate_cols), dtype=bool)
            selected_mask[best_per_group] = True

        selected_features = [col for col, sel in zip(candidate_cols, selected_mask) if sel]

        # Build new prepared instance
        prepared = replace(self)
        prepared.selected_features_ = selected_features
        prepared.group_mapping_ = group_mapping
        prepared.coef_ = coef
        prepared._all_candidate_columns = candidate_cols
        prepared._non_candidate_columns = non_candidate_cols
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature selection to data.

        Keeps selected features, non-candidate columns, and the outcome
        column (if present).

        Parameters
        ----------
        data : DataFrame
            Data to transform.

        Returns
        -------
        DataFrame with only selected columns.
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        keep_cols = []
        for col in data.columns:
            if col in self.selected_features_:
                keep_cols.append(col)
            elif col in self._non_candidate_columns:
                keep_cols.append(col)
            elif col == self.outcome:
                keep_cols.append(col)

        return data[keep_cols].copy()

    def get_selected_features(self) -> List[str]:
        """Return list of selected feature names."""
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing selected features.")
        return list(self.selected_features_)

    def get_group_mapping(self) -> Dict[str, int]:
        """Return mapping of column name to group ID."""
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing group mapping.")
        return dict(self.group_mapping_)
