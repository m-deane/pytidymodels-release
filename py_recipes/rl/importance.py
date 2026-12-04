"""
Per-generation feature-importance cache (decision §4 in the plan).

Permutation importance is the default and is computed via
``sklearn.inspection.permutation_importance`` against a small surrogate
model. SHAP is opt-in.

The cache exposes:

- ``refresh(...)`` — recompute importance from current data (called by
  the GA loop, throttled by ``refresh_every`` generations).
- ``get()`` — return the most recent vector (zeros until the first
  refresh runs).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class FeatureImportanceCache:
    """
    Cache the most recent per-feature importance vector.

    Parameters
    ----------
    method
        ``"permutation"`` (default), ``"shap"``, or ``"none"``.
    refresh_every
        Recompute on generations where ``generation % refresh_every == 0``.
        Other generations reuse the cached vector.
    n_repeats
        Permutation importance repeats. Lower = faster, noisier.
    random_state
        Seed forwarded to sklearn's permutation routine.
    """

    SUPPORTED = ("permutation", "shap", "none")

    def __init__(
        self,
        method: str = "permutation",
        refresh_every: int = 1,
        n_repeats: int = 3,
        random_state: int = 0,
    ):
        if method not in self.SUPPORTED:
            raise ValueError(f"method must be one of {self.SUPPORTED}, got {method!r}")
        if refresh_every <= 0:
            raise ValueError(f"refresh_every must be positive, got {refresh_every}")
        self.method = method
        self.refresh_every = int(refresh_every)
        self.n_repeats = int(n_repeats)
        self.random_state = int(random_state)
        self._cached: Optional[np.ndarray] = None
        self._n_features: Optional[int] = None
        self._last_generation: Optional[int] = None

    # --- API ------------------------------------------------------------

    def get(self) -> np.ndarray:
        """Return the cached importance vector (zeros if not yet refreshed)."""
        if self._cached is None:
            if self._n_features is None:
                raise RuntimeError("importance cache not initialised")
            return np.zeros(self._n_features, dtype=np.float32)
        return self._cached.copy()

    def refresh(
        self,
        *,
        generation: int,
        model,
        X: np.ndarray,
        y: np.ndarray,
    ) -> np.ndarray:
        """
        Compute importance for the active feature columns of ``X``.

        ``X`` must already be subset to the columns the GA cares about
        for this generation (typically the columns indexed by the best
        chromosome).
        """
        n_features = X.shape[1]
        self._n_features = n_features
        if self.method == "none":
            self._cached = np.zeros(n_features, dtype=np.float32)
            self._last_generation = generation
            return self._cached.copy()

        if generation % self.refresh_every != 0 and self._cached is not None:
            return self._cached.copy()

        if self.method == "permutation":
            self._cached = self._permutation_importance(model, X, y).astype(np.float32)
        elif self.method == "shap":
            self._cached = self._shap_importance(model, X).astype(np.float32)
        else:  # pragma: no cover - guarded above
            raise ValueError(self.method)
        self._last_generation = generation
        return self._cached.copy()

    # --- Internals ------------------------------------------------------

    def _permutation_importance(self, model, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        from sklearn.inspection import permutation_importance

        result = permutation_importance(
            model,
            X,
            y,
            n_repeats=self.n_repeats,
            random_state=self.random_state,
            n_jobs=1,
        )
        return result.importances_mean

    def _shap_importance(self, model, X: np.ndarray) -> np.ndarray:
        try:
            import shap
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "FeatureImportanceCache(method='shap') requires SHAP. "
                "Install with `pip install py-tidymodels[interpret]`."
            ) from exc

        explainer = shap.Explainer(model.predict, X)
        shap_values = explainer(X)
        # mean(|shap|) over rows is the canonical "global importance".
        return np.abs(shap_values.values).mean(axis=0)
