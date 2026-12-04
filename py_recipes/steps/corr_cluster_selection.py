"""
Correlation-cluster feature selection step.

Groups correlated features via Ward hierarchical clustering on a correlation-
distance matrix, then picks one representative per cluster.  Selection is
**order-independent**: the same features are chosen regardless of column order,
unlike the greedy pair-pruning used by StepSelectCorr.
"""

from typing import Dict, List, Optional
import pandas as pd
import numpy as np


class StepSelectCorrCluster:
    """Order-independent correlation-cluster feature selection.

    Uses Ward hierarchical clustering on a correlation distance matrix
    (D = 1 - |corr|) to group correlated predictors into clusters, then picks
    one representative per cluster.  The result is independent of column order
    and guarantees a diverse, non-redundant feature set.

    Parameters
    ----------
    outcome : str
        Name of the outcome column.  Required for ``representative='max_target_corr'``.
    threshold : float
        Correlation threshold that defines cluster boundaries.  Features whose
        absolute pairwise correlation exceeds *threshold* will be grouped into
        the same cluster.  Equivalently, the dendrogram is cut at distance
        ``1 - threshold``.  Default 0.8.
    corr_method : {"pearson", "spearman"}
        Method used to compute the feature correlation matrix.  Default "pearson".
    linkage : str
        Linkage criterion passed to ``scipy.cluster.hierarchy.linkage``.
        Default "ward".
    representative : {"max_target_corr", "first"}
        How to choose one feature from each cluster.

        - ``"max_target_corr"`` (default): keep the feature with the highest
          absolute correlation to *outcome*.
        - ``"first"``: keep the feature with the lowest positional index in the
          original DataFrame columns — always deterministic, no outcome required.
    random_state : int or None
        Reserved for future use (no stochastic components currently).

    Attributes
    ----------
    _selected_features : list of str
        Populated after :meth:`prep`.
    _cluster_labels : dict
        Maps each candidate feature name to its integer cluster id.
    _is_fitted : bool
        True after :meth:`prep` has been called.

    Examples
    --------
    >>> step = StepSelectCorrCluster(outcome='y', threshold=0.8)
    >>> step.prep(train_df)
    >>> baked = step.bake(train_df)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    def __init__(
        self,
        outcome: str,
        threshold: float = 0.8,
        corr_method: str = "pearson",
        linkage: str = "ward",
        representative: str = "max_target_corr",
        random_state: Optional[int] = None,
    ) -> None:
        if corr_method not in ("pearson", "spearman"):
            raise ValueError(f"corr_method must be 'pearson' or 'spearman', got '{corr_method}'")
        if representative not in ("max_target_corr", "first"):
            raise ValueError(
                f"representative must be 'max_target_corr' or 'first', " f"got '{representative}'"
            )
        if not (0.0 < threshold <= 1.0):
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")

        self.outcome = outcome
        self.threshold = threshold
        self.corr_method = corr_method
        self.linkage = linkage
        self.representative = representative
        self.random_state = random_state

        self._selected_features: List[str] = []
        self._cluster_labels: Dict[str, int] = {}
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # prep
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectCorrCluster":
        """Fit the clustering on training data.

        Parameters
        ----------
        data : pd.DataFrame
            Training data that includes both predictors and outcome.
        training : bool
            Ignored (kept for recipe-pipeline compatibility).

        Returns
        -------
        self
        """
        from scipy.cluster.hierarchy import linkage as sp_linkage, fcluster
        from scipy.spatial.distance import squareform

        # Identify numeric predictor columns (exclude outcome + datetime cols)
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        predictor_cols = [c for c in numeric_cols if c != self.outcome]

        if len(predictor_cols) == 0:
            self._selected_features = []
            self._cluster_labels = {}
            self._is_fitted = True
            return self

        if len(predictor_cols) == 1:
            # Single predictor — trivially its own cluster
            self._cluster_labels = {predictor_cols[0]: 1}
            self._selected_features = predictor_cols[:]
            self._is_fitted = True
            return self

        # --- Step 1: compute absolute correlation matrix ------------------
        X = data[predictor_cols]
        corr_matrix = X.corr(method=self.corr_method).abs()

        # Fill NaN (can arise from constant columns) with 0
        corr_matrix = corr_matrix.fillna(0.0)

        # Ensure diagonal is exactly 1 (floating point safety).
        # pandas 3 exposes a read-only values array, so write a copy.
        corr_values = np.array(corr_matrix.to_numpy(), copy=True, dtype=float)
        np.fill_diagonal(corr_values, 1.0)
        corr_matrix = pd.DataFrame(
            corr_values, index=corr_matrix.index, columns=corr_matrix.columns
        )

        # --- Step 2: distance matrix D = 1 - |C| clipped to [0, 1] ------
        dist_matrix = (1.0 - corr_matrix).clip(lower=0.0, upper=1.0)

        # scipy linkage expects condensed (1-D) form
        condensed = squareform(dist_matrix.values, checks=False)

        # --- Step 3: hierarchical clustering ------------------------------
        Z = sp_linkage(condensed, method=self.linkage)

        # Cut at distance = 1 - threshold
        cut_distance = float(np.clip(1.0 - self.threshold, 0.0, 1.0))
        labels = fcluster(Z, t=cut_distance, criterion="distance")

        # labels is 1-indexed int array aligned with predictor_cols
        self._cluster_labels = {col: int(lbl) for col, lbl in zip(predictor_cols, labels)}

        # --- Step 4: pick one representative per cluster ------------------
        cluster_ids = sorted(set(labels))
        selected: List[str] = []

        if self.representative == "max_target_corr" and self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectCorrCluster: representative='max_target_corr' requires "
                f"the outcome column {self.outcome!r} to be present in the data "
                f"passed to prep(), but it was not found (columns: "
                f"{list(data.columns)}). Either include {self.outcome!r} in the "
                f"training data or use representative='first' instead."
            )

        if self.representative == "max_target_corr":
            # Compute absolute correlation of each predictor with the outcome
            y = data[self.outcome]
            target_corrs: Dict[str, float] = {}
            for col in predictor_cols:
                try:
                    c = data[col].corr(y, method=self.corr_method)
                    target_corrs[col] = abs(float(c)) if not np.isnan(c) else 0.0
                except Exception:
                    target_corrs[col] = 0.0

            for cid in cluster_ids:
                members = [c for c, l in self._cluster_labels.items() if l == cid]
                # Pick member with highest |corr(feature, y)|
                rep = max(members, key=lambda c: target_corrs.get(c, 0.0))
                selected.append(rep)
        else:
            # "first": pick the member whose position in predictor_cols is lowest
            col_index = {col: i for i, col in enumerate(predictor_cols)}
            for cid in cluster_ids:
                members = [c for c, l in self._cluster_labels.items() if l == cid]
                rep = min(members, key=lambda c: col_index[c])
                selected.append(rep)

        # Preserve original column order for determinism
        order = {col: i for i, col in enumerate(predictor_cols)}
        self._selected_features = sorted(selected, key=lambda c: order[c])

        self._is_fitted = True
        return self

    # ------------------------------------------------------------------
    # bake
    # ------------------------------------------------------------------

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted selection: drop non-representative predictors.

        Parameters
        ----------
        data : pd.DataFrame
            Data to transform (training or new data).

        Returns
        -------
        pd.DataFrame
            Data with only the representative features (plus outcome and any
            non-numeric columns) retained.

        Raises
        ------
        NotFittedError
            If :meth:`prep` has not been called yet.
        """
        from sklearn.exceptions import NotFittedError

        if not self._is_fitted:
            raise NotFittedError("StepSelectCorrCluster: call prep() before bake().")

        result = data.copy()

        # Numeric columns excluding the outcome
        numeric_cols = result.select_dtypes(include=[np.number]).columns.tolist()
        numeric_predictors = [c for c in numeric_cols if c != self.outcome]

        # Drop numeric predictors that were not selected as representatives
        cols_to_drop = [c for c in numeric_predictors if c not in self._selected_features]
        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)

        return result
