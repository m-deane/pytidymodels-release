"""Sparse PCA recipe step (sklearn ``SparsePCA``).

Unsupervised. Loadings are L1-sparse; this is not ordinary PCA.
"""

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Union

import numpy as np
import pandas as pd

from py_recipes.steps.umap_step import _numeric_columns


@dataclass
class StepPCASparse:
    """Sparse principal components.

    Attributes:
        columns: Columns to transform. None selects numeric predictors.
        num_comp: Number of sparse components. None keeps ``min(2, n_columns)``.
        alpha: L1 penalty passed to ``sklearn.decomposition.SparsePCA``.
        max_iter: Iteration cap (kept off the dashboard catalog).
    """

    columns: Union[List[str], Callable, str, None] = None
    num_comp: Optional[int] = None
    alpha: float = 1.0
    max_iter: int = 200

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepPCASparse":
        """Fit SparsePCA."""
        from sklearn.decomposition import SparsePCA

        if self.alpha < 0:
            raise ValueError("step_pca_sparse alpha must be >= 0, got {0}".format(self.alpha))
        cols = _numeric_columns(self.columns, data)
        if len(cols) == 0:
            return PreparedStepPCASparse(columns=[], pca=None, num_comp=0)
        if self.num_comp is None:
            n_components = min(2, len(cols))
        else:
            if int(self.num_comp) < 1:
                raise ValueError(
                    "step_pca_sparse num_comp must be >= 1, got {0}".format(self.num_comp)
                )
            n_components = min(int(self.num_comp), len(cols), len(data))
        pca = SparsePCA(
            n_components=n_components,
            alpha=float(self.alpha),
            random_state=42,
            max_iter=int(self.max_iter),
        )
        pca.fit(data[cols])
        return PreparedStepPCASparse(columns=cols, pca=pca, num_comp=int(pca.n_components_))


@dataclass
class PreparedStepPCASparse:
    """Fitted sparse PCA. Source columns are replaced by SPC1..k."""

    columns: List[str]
    pca: Optional[Any]
    num_comp: int

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted sparse components."""
        result = data.copy()
        if self.pca is None or len(self.columns) == 0:
            return result
        existing = [col for col in self.columns if col in result.columns]
        if len(existing) == 0:
            return result
        values = self.pca.transform(result[existing])
        result = result.drop(columns=existing)
        width = values.shape[1]
        for i in range(width):
            result["SPC{0}".format(i + 1)] = values[:, i]
        return result
