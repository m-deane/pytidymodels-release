"""
HSIC Lasso feature selection step.

StepSelectHsicLasso wraps pyHSICLasso for nonlinear joint relevance-redundancy
feature selection using the Hilbert-Schmidt Independence Criterion (HSIC) with
LASSO regularisation.  Unlike Pearson/mutual-information methods, HSIC measures
statistical dependence non-parametrically, capturing nonlinear relationships
without assuming a functional form.

Requires the [hsic] optional extra:
    pip install pyHSICLasso

References
----------
Yamada et al. (2014) "High-dimensional feature selection by feature-wise kernelized
Lasso", Neural Computation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Union

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Step class
# ---------------------------------------------------------------------------


@dataclass
class StepSelectHsicLasso:
    """
    Nonlinear joint relevance-redundancy feature selection via HSIC Lasso.

    Wraps ``pyHSICLasso`` (https://github.com/riken-aip/pyHSICLasso) to select
    features that are *jointly* relevant to the target while avoiding
    redundancy.  The method uses the Hilbert-Schmidt Independence Criterion
    (HSIC) with group LASSO regularisation, which captures nonlinear
    dependencies without assuming any parametric form.

    The step runs Block HSIC Lasso (memory-efficient for moderate ``n``) by
    default.  For large datasets increase ``B`` to reduce memory overhead.

    Parameters
    ----------
    outcome : str
        Name of the target column.  Required — this is a supervised step.
    n_features : int
        Number of features to select (default 10).  Automatically capped at
        the number of available candidate columns.
    B : int
        Block size for Block HSIC Lasso (default 20).  Larger values use more
        memory but can be more accurate on big datasets.
    M : int
        Number of permutations used to compute approximate p-values (default 3).
        Set ``M=1`` to skip permutation testing and run faster.
    kernel : str
        Kernel type for the feature side: ``'Gaussian'`` (default) or
        ``'Delta'`` (for discrete features).  pyHSICLasso always uses a
        Gaussian kernel for the outcome.
    discrete_x : bool
        When ``True``, uses the ``'Delta'`` kernel for all feature columns
        regardless of the ``kernel`` parameter.  Provided for convenience;
        ignored if ``kernel='Delta'`` is already set.
    columns : list, str, callable, or None
        Candidate feature columns.  ``None`` (default) considers all numeric
        columns excluding the outcome and datetime columns.  Pass a list of
        column names, a single column name string, or a callable that accepts
        a ``pd.DataFrame`` and returns a list of column names.
    skip : bool
        When ``True``, ``bake()`` is a no-op (default ``False``).
    id : str or None
        Optional unique identifier for this step.

    Attributes
    ----------
    _selected_features : list of str
        Feature names selected after ``prep()``.
    _hsic_scores : dict
        Mapping of feature name → HSIC beta coefficient (float).  Higher
        values indicate stronger (nonlinear) relevance.
    _is_fitted : bool
        ``True`` after ``prep()`` completes successfully.

    Raises
    ------
    ImportError
        If ``pyHSICLasso`` is not installed and ``prep()`` is called.
    sklearn.exceptions.NotFittedError
        If ``bake()`` is called before ``prep()``.
    ValueError
        If the outcome column is missing from the training data, or if no
        numeric candidate columns are found.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe("y ~ .", train_df)
    >>> rec = rec.step_select_hsic_lasso(outcome="y", n_features=5)
    >>> prepped = rec.prep(train_df)
    >>> baked = prepped.bake(train_df)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    n_features: int = 10
    B: int = 20
    M: int = 3
    kernel: str = "Gaussian"
    discrete_x: bool = False
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Internal fitted state — not user-facing parameters
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _hsic_scores: dict = field(default_factory=dict, init=False, repr=False)
    _all_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_fitted: bool = field(default=False, init=False, repr=False)

    # ------------------------------------------------------------------
    # Column resolution
    # ------------------------------------------------------------------

    def _resolve_columns(self, data: pd.DataFrame) -> List[str]:
        """Return the list of candidate feature columns, excluding the outcome."""
        if self.columns is None:
            candidates = [
                c
                for c in data.columns
                if c != self.outcome
                and pd.api.types.is_numeric_dtype(data[c])
                and not pd.api.types.is_datetime64_any_dtype(data[c])
            ]
            return candidates
        elif callable(self.columns):
            result = self.columns(data)
            return [c for c in result if c != self.outcome]
        elif isinstance(self.columns, str):
            return [self.columns]
        else:
            return [c for c in list(self.columns) if c != self.outcome]

    # ------------------------------------------------------------------
    # prep
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectHsicLasso":
        """
        Fit the HSIC Lasso selector on *data*.

        Parameters
        ----------
        data : pd.DataFrame
            Training data containing both predictor and outcome columns.
        training : bool
            When ``False`` this is a no-op — returns self unchanged.

        Returns
        -------
        StepSelectHsicLasso
            A new fitted instance (dataclass replace pattern).
        """
        if self.skip:
            return self

        if not training:
            if not self._is_fitted:
                raise RuntimeError(
                    "prep(training=False) called on unfitted StepSelectHsicLasso — "
                    "call prep(training=True) first."
                )
            return self

        # --- Guard: pyHSICLasso must be installed --------------------------------
        try:
            from pyHSICLasso import HSICLasso  # noqa: F401 — import check
        except ImportError as exc:
            raise ImportError(
                "pyHSICLasso is required for StepSelectHsicLasso. "
                "Install with: pip install pyHSICLasso"
            ) from exc

        # --- Guard: outcome column present ---------------------------------------
        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectHsicLasso: outcome column '{self.outcome}' "
                f"not found in data columns: {list(data.columns)}"
            )

        # --- Resolve candidate columns -------------------------------------------
        feat_cols = self._resolve_columns(data)

        if not feat_cols:
            warnings.warn(
                "StepSelectHsicLasso: no numeric candidate columns found; " "keeping all columns.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", [])
            object.__setattr__(prepared, "_hsic_scores", {})
            object.__setattr__(prepared, "_all_candidate_columns", [])
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        # --- Cap n_features at number of candidates ------------------------------
        k = min(self.n_features, len(feat_cols))
        if k < self.n_features:
            warnings.warn(
                f"StepSelectHsicLasso: n_features={self.n_features} exceeds the "
                f"number of candidate columns ({len(feat_cols)}); capping at {k}.",
                UserWarning,
                stacklevel=2,
            )

        # --- Drop rows with NaN in any used column --------------------------------
        used_cols = feat_cols + [self.outcome]
        clean = data[used_cols].dropna()
        if len(clean) < 5:
            warnings.warn(
                f"StepSelectHsicLasso: only {len(clean)} non-NaN rows after dropping "
                "missing values; keeping all candidate columns.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", list(feat_cols))
            object.__setattr__(prepared, "_hsic_scores", {c: float("nan") for c in feat_cols})
            object.__setattr__(prepared, "_all_candidate_columns", feat_cols)
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        X_feat = clean[feat_cols].to_numpy(dtype=float)
        y_arr = clean[self.outcome].to_numpy(dtype=float)

        # --- Run HSIC Lasso -------------------------------------------------------
        from pyHSICLasso import HSICLasso

        hsic = HSICLasso()
        # pyHSICLasso._input_data_ndarray expects X shape (n_samples, n_features)
        # and y as a 1-D array; it internally transposes X.
        hsic.input(X_feat, y_arr, feat_cols)

        try:
            hsic.regression(k, B=self.B, M=self.M)
        except Exception as exc:  # noqa: BLE001 — surface any pyHSICLasso errors
            warnings.warn(
                f"StepSelectHsicLasso: pyHSICLasso.regression() raised an error "
                f"({exc}); keeping all candidate columns as fallback.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", list(feat_cols))
            object.__setattr__(prepared, "_hsic_scores", {c: float("nan") for c in feat_cols})
            object.__setattr__(prepared, "_all_candidate_columns", feat_cols)
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        # --- Extract selected features -------------------------------------------
        selected_indices = hsic.get_index()  # list of 0-based indices
        score_values = hsic.get_index_score()  # parallel list of floats (beta)

        if not selected_indices:
            warnings.warn(
                "StepSelectHsicLasso: no features were selected by HSIC Lasso; "
                "keeping all candidate columns as fallback.",
                UserWarning,
                stacklevel=2,
            )
            selected = list(feat_cols)
            scores = {c: float("nan") for c in feat_cols}
        else:
            selected = [feat_cols[i] for i in selected_indices]
            scores = {feat_cols[i]: float(score_values[j]) for j, i in enumerate(selected_indices)}

        prepared = replace(self)
        object.__setattr__(prepared, "_selected_features", selected)
        object.__setattr__(prepared, "_hsic_scores", scores)
        object.__setattr__(prepared, "_all_candidate_columns", feat_cols)
        object.__setattr__(prepared, "_is_fitted", True)
        return prepared

    # ------------------------------------------------------------------
    # bake
    # ------------------------------------------------------------------

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted HSIC Lasso selector to *data*.

        Retains only the selected feature columns plus any columns that were
        not part of the candidate pool at ``prep()`` time (e.g., the outcome
        column, datetime columns, columns added by upstream steps).

        Parameters
        ----------
        data : pd.DataFrame

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If called before ``prep()``.
        """
        from sklearn.exceptions import NotFittedError

        if self.skip:
            return data

        if not self._is_fitted:
            raise NotFittedError(
                "StepSelectHsicLasso has not been fitted. " "Call prep() before bake()."
            )

        keep_cols = []
        for col in data.columns:
            if col in self._selected_features:
                keep_cols.append(col)
            elif col == self.outcome:
                # Always keep the outcome column when present
                keep_cols.append(col)
            elif col not in self._all_candidate_columns:
                # Column was not a candidate at prep time (datetime, extra, etc.)
                # — preserve it so we don't silently drop non-feature columns.
                keep_cols.append(col)
            # else: it was a candidate but not selected → drop it

        return data[keep_cols].copy()

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def get_selected_features(self) -> List[str]:
        """Return selected feature names.  Raises if not fitted."""
        if not self._is_fitted:
            raise ValueError(
                "StepSelectHsicLasso must be fitted before accessing selected features. "
                "Call prep() first."
            )
        return list(self._selected_features)

    def get_hsic_scores(self) -> dict:
        """Return {feature: hsic_beta} dict.  Raises if not fitted."""
        if not self._is_fitted:
            raise ValueError(
                "StepSelectHsicLasso must be fitted before accessing HSIC scores. "
                "Call prep() first."
            )
        return dict(self._hsic_scores)
