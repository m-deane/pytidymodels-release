"""UMAP embedding step.

``umap-learn`` is an optional extra (``pip install 'py-tidymodels[umap]'``).
The step is importable without that package; ``prep`` raises ``ImportError``
when the extra is missing.
"""

from dataclasses import dataclass
from typing import Any, Callable, List, Optional, Union

import numpy as np
import pandas as pd

from py_recipes.selectors import resolve_selector


def _numeric_columns(columns, data: pd.DataFrame) -> List[str]:
    """Resolve columns, excluding the recipe outcome when the selector is omitted."""
    if columns is None:
        cols = data.select_dtypes(include=[np.number]).columns.tolist()
        outcome = getattr(data, "_recipe_outcome", None)
        if outcome and outcome in cols:
            cols.remove(outcome)
        return cols
    return list(resolve_selector(columns, data))


@dataclass
class StepUMAP:
    """Project numeric columns with UMAP.

    Attributes:
        columns: Columns to embed. None selects numeric predictors.
        n_neighbors: Local neighborhood size (clamped to ``n_samples - 1``).
        n_components: Embedding dimension.
        min_dist: UMAP minimum distance between points in the embedding.
        metric: Distance metric passed to ``umap.UMAP``.
        random_state: Seed forwarded to ``umap.UMAP``.
    """

    columns: Union[List[str], Callable, str, None] = None
    n_neighbors: int = 15
    n_components: int = 2
    min_dist: float = 0.1
    metric: str = "euclidean"
    random_state: int = 42

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepUMAP":
        """Fit a UMAP reducer on the resolved numeric columns."""
        if self.n_neighbors < 2:
            raise ValueError("step_umap n_neighbors must be >= 2, got {0}".format(self.n_neighbors))
        if self.n_components < 1:
            raise ValueError(
                "step_umap n_components must be >= 1, got {0}".format(self.n_components)
            )
        if self.min_dist < 0:
            raise ValueError("step_umap min_dist must be >= 0, got {0}".format(self.min_dist))

        cols = _numeric_columns(self.columns, data)
        if len(cols) == 0:
            return PreparedStepUMAP(columns=[], reducer=None, n_components=0)

        try:
            import umap
        except ImportError as exc:
            raise ImportError(
                "step_umap requires umap-learn. Install with: pip install 'py-tidymodels[umap]'"
            ) from exc

        n_samples = len(data)
        n_neighbors = min(int(self.n_neighbors), max(2, n_samples - 1))
        n_components = min(int(self.n_components), len(cols))
        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            n_components=n_components,
            min_dist=float(self.min_dist),
            metric=self.metric,
            random_state=self.random_state,
            verbose=False,
        )
        reducer.fit(data[cols])
        return PreparedStepUMAP(columns=cols, reducer=reducer, n_components=n_components)


@dataclass
class PreparedStepUMAP:
    """Fitted UMAP step. Original embedding columns are replaced by UMAP1..k."""

    columns: List[str]
    reducer: Optional[Any]
    n_components: int

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the fitted reducer."""
        result = data.copy()
        if self.reducer is None or len(self.columns) == 0:
            return result
        existing = [col for col in self.columns if col in result.columns]
        if len(existing) != len(self.columns):
            missing = [col for col in self.columns if col not in result.columns]
            raise ValueError("step_umap bake is missing columns: {0}".format(missing))
        embedded = self.reducer.transform(result[self.columns])
        result = result.drop(columns=list(self.columns))
        for i in range(self.n_components):
            result["UMAP{0}".format(i + 1)] = embedded[:, i]
        return result
