"""
Purged-background SHAP feature selection for py-recipes.

StepSelectPurgedBackgroundSHAP enforces the purged-background invariant
(textbook Ch. 5 §5.8, Invariant 5.1): for every walk-forward or CPCV fold the
SHAP background set B is drawn exclusively from the *purged training fold*,
the explainer is rebuilt per fold, and it is never shared across train/test
boundaries.

The step also supports:

  - ``n_background``: number of rows to sample from the purged training fold
    for the background (default 256; textbook default).
  - ``embargo_rows``: number of rows to drop from the *end* of the training
    fold before sampling the background, corresponding to the embargo
    ``h = max(label_horizon, 2*τ_int)`` from Ch. 2 §2.3.
  - ``background_mode``: ``"expanding"`` (default) or ``"rolling"`` — mirrors
    the CV splitter's window mode.  Under ``"rolling"`` a fixed-size window of
    the most recent ``rolling_window`` rows of the training fold is used as the
    background pool before embargo is applied.
  - ``feature_perturbation``: ``"interventional"`` (default, correct under
    correlation per Janzing 2020) or ``"tree_path_dependent"``.

Per-fold importance is averaged via mean absolute SHAP.  The deployment gate
(Nogueira-Brown Φ̂ > 0.75, CI_lower > 0.5) is checked when ``cv_splitter``
is supplied.

Dependencies: ``shap`` (required); ``lightgbm`` or another tree model for
``TreeExplainer``; ``arch`` optional (same as block_permutation.py).
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Literal, Optional, Union, Any

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

from py_recipes.steps.block_permutation import _nogueira_brown


class StepSelectPurgedBackgroundSHAP:
    """
    Feature selection using SHAP mean-absolute-importance computed per fold
    with a purged, embargo-respecting background dataset.

    Args:
        outcome:
            Name of the outcome (target) column.
        n_background:
            Rows to sample from the purged training fold for the SHAP
            background (default 256).
        embargo_rows:
            Rows to drop from the end of the training fold before sampling,
            matching the CV embargo setting (default 0).
        background_mode:
            ``"expanding"`` (default) — background pool is the entire purged
            training fold.  ``"rolling"`` — only the last ``rolling_window``
            rows of the training fold are used as the pool.
        rolling_window:
            Size of the rolling background pool; only used when
            ``background_mode="rolling"`` (default 500).
        feature_perturbation:
            ``"interventional"`` (default) or ``"tree_path_dependent"``.
        threshold:
            Minimum mean-|SHAP| importance to retain a feature (default 0.0).
        n_features_to_select:
            If set, keep exactly this many top features (overrides
            ``threshold``).
        estimator:
            sklearn-compatible tree estimator.  Defaults to
            ``LGBMRegressor(n_estimators=200, num_leaves=31,
            learning_rate=0.05, random_state=42)`` with fallback to
            ``RandomForestRegressor`` when lightgbm is unavailable.
        cv_splitter:
            Optional time-series cross-validator.  When supplied, SHAP is
            computed per fold; ``fold_importances_`` and ``stability_`` are
            populated.
        random_state:
            Random seed for background sampling.

    Attributes (set after ``prep()``)
    ------------------------------------
    _selected_features : list[str]
    _importances : dict[str, float]
        Mean absolute SHAP per feature.
    fold_importances_ : pd.DataFrame | None
        Per-fold importances (rows=features, cols=fold_0…fold_k).
    stability_ : dict | None
        Nogueira-Brown stability diagnostics.

    Examples:
        >>> step = StepSelectPurgedBackgroundSHAP(
        ...     outcome='y', n_background=256, embargo_rows=5,
        ...     n_features_to_select=10, random_state=0
        ... )
        >>> step.prep(X_train, y_train)
        >>> X_selected = step.bake(X_test)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    def __init__(
        self,
        outcome: str,
        n_background: int = 256,
        embargo_rows: int = 0,
        background_mode: Literal["expanding", "rolling"] = "expanding",
        rolling_window: int = 500,
        feature_perturbation: Literal["interventional", "tree_path_dependent"] = "interventional",
        threshold: float = 0.0,
        n_features_to_select: Optional[int] = None,
        estimator: Optional[Any] = None,
        cv_splitter: Optional[Any] = None,
        random_state: Optional[int] = None,
        use_partition_explainer: bool = False,
    ) -> None:
        if n_background < 1:
            raise ValueError(f"n_background must be >= 1; got {n_background}")
        if embargo_rows < 0:
            raise ValueError(f"embargo_rows must be >= 0; got {embargo_rows}")
        if background_mode not in ("expanding", "rolling"):
            raise ValueError(
                f"background_mode must be 'expanding' or 'rolling'; got {background_mode!r}"
            )
        if feature_perturbation == "auto":
            raise ValueError(
                "feature_perturbation='auto' is forbidden — its behavior has changed "
                "across shap versions. Specify 'interventional' (default, correct for "
                "selection) or 'tree_path_dependent' explicitly."
            )
        if feature_perturbation not in ("interventional", "tree_path_dependent"):
            raise ValueError(
                f"feature_perturbation must be 'interventional' or "
                f"'tree_path_dependent'; got {feature_perturbation!r}"
            )

        self.outcome = outcome
        self.n_background = n_background
        self.embargo_rows = embargo_rows
        self.background_mode = background_mode
        self.rolling_window = rolling_window
        self.feature_perturbation = feature_perturbation
        self.threshold = threshold
        self.n_features_to_select = n_features_to_select
        self.estimator = estimator
        self.cv_splitter = cv_splitter
        self.random_state = random_state
        self.use_partition_explainer = use_partition_explainer

        self._selected_features: Optional[List[str]] = None
        self._importances: Optional[Dict[str, float]] = None
        self.fold_importances_: Optional[pd.DataFrame] = None
        self.stability_: Optional[Dict] = None
        self._is_fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_estimator(self) -> Any:
        if self.estimator is not None:
            return self.estimator
        try:
            import lightgbm as lgb

            return lgb.LGBMRegressor(
                n_estimators=200,
                num_leaves=31,
                learning_rate=0.05,
                random_state=42,
                verbose=-1,
            )
        except ImportError:
            from sklearn.ensemble import RandomForestRegressor

            return RandomForestRegressor(n_estimators=100, random_state=42)

    def _purged_background(
        self,
        X_train: pd.DataFrame,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """
        Build the background set from the purged training fold.

        Applies embargo (drop last ``embargo_rows`` rows), applies rolling
        window if ``background_mode="rolling"``, then samples up to
        ``n_background`` rows without replacement.
        """
        n_drop = max(0, self.embargo_rows)
        if n_drop >= len(X_train):
            warnings.warn(
                "StepSelectPurgedBackgroundSHAP: embargo_rows >= training fold "
                "size; using full training fold as background pool.",
                UserWarning,
                stacklevel=3,
            )
            pool = X_train
        else:
            pool = X_train.iloc[: len(X_train) - n_drop]

        if self.background_mode == "rolling" and len(pool) > self.rolling_window:
            pool = pool.iloc[-self.rolling_window :]

        n_sample = min(self.n_background, len(pool))
        idx = rng.choice(len(pool), size=n_sample, replace=False)
        return pool.iloc[sorted(idx)]

    def _shap_importances(
        self,
        estimator: Any,
        X_train: pd.DataFrame,
        X_test: pd.DataFrame,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Compute mean-|SHAP| importances on X_test using a purged-background
        interventional explainer.  Returns 1-D array (n_features,).

        When ``use_partition_explainer=True``, uses ``shap.PartitionExplainer``
        with a fold-local Spearman linkage matrix (Owen-value group attribution)
        instead of ``shap.TreeExplainer``.
        """
        try:
            import shap
        except ImportError:
            raise ImportError(
                "The 'shap' library is required for StepSelectPurgedBackgroundSHAP. "
                "Install with: pip install shap"
            )

        X_bg = self._purged_background(X_train, rng)

        if self.use_partition_explainer:
            import scipy.cluster.hierarchy as sch
            from scipy.spatial.distance import squareform

            # Build fold-local Spearman linkage from purged background features
            corr = pd.DataFrame(X_bg).corr(method="spearman").abs()
            corr_vals = np.clip(corr.values, 0.0, 1.0)
            dist = squareform(1.0 - corr_vals, checks=False)
            linkage = sch.linkage(dist, method="average")

            # PartitionExplainer: masker encodes the feature partition tree
            masker = shap.maskers.Partition(X_bg, clustering=linkage)
            explainer = shap.PartitionExplainer(estimator.predict, masker)
            phi = explainer(X_test).values
            shap_vals = np.abs(phi)
        else:
            if self.feature_perturbation == "interventional":
                explainer = shap.TreeExplainer(
                    estimator,
                    data=X_bg,
                    feature_perturbation="interventional",
                )
            else:
                explainer = shap.TreeExplainer(estimator)

            shap_vals = explainer.shap_values(X_test)

            # Normalise to (n_samples, n_features) of absolute values
            if isinstance(shap_vals, list):
                shap_vals = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
            else:
                shap_vals = np.abs(shap_vals)

        if shap_vals.ndim == 3:
            shap_vals = shap_vals.mean(axis=2)

        return np.atleast_2d(shap_vals).mean(axis=0)

    def _select_features(
        self,
        feature_names: List[str],
        scores: np.ndarray,
    ) -> List[str]:
        if self.n_features_to_select is not None:
            k = max(1, min(int(self.n_features_to_select), len(feature_names)))
            top = np.argsort(scores)[::-1][:k]
            return [feature_names[i] for i in top]
        selected = [f for f, s in zip(feature_names, scores) if s > self.threshold]
        if not selected:
            best = int(np.argmax(scores))
            selected = [feature_names[best]]
            warnings.warn(
                "StepSelectPurgedBackgroundSHAP: no features exceeded "
                f"threshold={self.threshold}. Keeping the single best feature "
                f"({feature_names[best]!r}).",
                UserWarning,
                stacklevel=3,
            )
        return selected

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectPurgedBackgroundSHAP":
        """
        Fit the step: compute per-fold purged-background SHAP importances
        and select features.

        Args:
            data: Full DataFrame including the outcome column.
            training: Unused; present for recipe framework compatibility.
        """
        from sklearn.base import clone

        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectPurgedBackgroundSHAP: outcome column '{self.outcome}' "
                "not found in data."
            )
        y = data[self.outcome]
        X = data

        feature_cols = [c for c in X.columns if c != self.outcome]
        feature_cols = [c for c in feature_cols if not pd.api.types.is_datetime64_any_dtype(X[c])]
        feature_cols = X[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        if not feature_cols:
            raise ValueError("StepSelectPurgedBackgroundSHAP: no numeric predictor columns found.")

        X_feat = X[feature_cols].reset_index(drop=True)
        y_arr = y.reset_index(drop=True) if hasattr(y, "reset_index") else pd.Series(y)

        estimator = self._get_estimator()
        seed = self.random_state if self.random_state is not None else 0

        if self.cv_splitter is not None:
            fold_imps: List[np.ndarray] = []
            for fold_idx, (tr_idx, te_idx) in enumerate(self.cv_splitter.split(X_feat, y_arr)):
                X_tr = X_feat.iloc[tr_idx]
                y_tr = y_arr.iloc[tr_idx]
                X_te = X_feat.iloc[te_idx]

                rng = np.random.default_rng(seed + fold_idx)
                est = clone(estimator)
                est.fit(X_tr.values, y_tr.values)

                try:
                    imp = self._shap_importances(est, X_tr, X_te, rng)
                except Exception as exc:
                    warnings.warn(
                        f"StepSelectPurgedBackgroundSHAP: fold {fold_idx} SHAP "
                        f"failed ({exc}); skipping fold.",
                        UserWarning,
                        stacklevel=2,
                    )
                    continue
                fold_imps.append(imp)

            if not fold_imps:
                raise RuntimeError(
                    "StepSelectPurgedBackgroundSHAP: all folds failed; "
                    "check estimator and shap compatibility."
                )

            mean_imp = np.mean(np.vstack(fold_imps), axis=0)
            self.fold_importances_ = pd.DataFrame(
                np.vstack(fold_imps).T,
                index=feature_cols,
                columns=[f"fold_{i}" for i in range(len(fold_imps))],
            )

            # Nogueira-Brown stability
            Z = np.array(
                [[1 if v > self.threshold else 0 for v in imp] for imp in fold_imps], dtype=float
            )
            phi, ci_lo, ci_hi = _nogueira_brown(Z)
            self.stability_ = {
                "phi_hat": phi,
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "passes_gate": (phi > 0.75 and ci_lo > 0.5),
            }

        else:
            # Single-pass: fit on full data, score on full data
            rng = np.random.default_rng(seed)
            est = clone(estimator)
            est.fit(X_feat.values, y_arr.values)
            mean_imp = self._shap_importances(est, X_feat, X_feat, rng)

        self._importances = {col: float(v) for col, v in zip(feature_cols, mean_imp)}
        self._selected_features = self._select_features(feature_cols, mean_imp)
        self._is_fitted = True
        return self

    def bake(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply feature selection to *X*."""
        if not self._is_fitted or self._selected_features is None:
            raise NotFittedError(
                "This StepSelectPurgedBackgroundSHAP instance has not been "
                "fitted yet.  Call prep() before bake()."
            )

        cols_to_keep = list(self._selected_features)
        if self.outcome in X.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        present = [c for c in cols_to_keep if c in X.columns]
        return X[present].copy()
