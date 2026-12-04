"""
Leakage-safe fold-aware feature selection step for py-recipes.

StepSelectFoldAwareImportance computes feature importances exclusively on data
the fitted model has NOT seen, preventing the train-set leakage that affects
step_select_shap and step_select_permutation when used inside tuning loops or
backtests.

Two guard modes:
    - ``guard='inner_cv'`` (default): TimeSeriesSplit inner CV — fit on train
      folds, score on test folds, average across folds.
    - ``guard='holdout'``: Reserve the last ``holdout_frac`` rows (temporal
      ordering preserved) as a holdout.  Fit estimator on the non-holdout
      portion, score on the holdout.

Three importance methods:
    - ``method='permutation'`` (default): sklearn permutation_importance.
    - ``method='shap'``: SHAP TreeExplainer (falls back to permutation with a
      warning for non-tree estimators).  Handles 3-D SHAP arrays
      (samples × features × classes) by collapsing the class axis first.
    - ``method='f_regression'``: scipy/sklearn f_regression — no estimator
      required.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Any

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

# ---------------------------------------------------------------------------
# Tree-based model type names used to decide whether TreeExplainer is safe
# ---------------------------------------------------------------------------
_TREE_TYPES = frozenset(
    [
        "RandomForestRegressor",
        "RandomForestClassifier",
        "ExtraTreesRegressor",
        "ExtraTreesClassifier",
        "GradientBoostingRegressor",
        "GradientBoostingClassifier",
        "DecisionTreeRegressor",
        "DecisionTreeClassifier",
        "XGBRegressor",
        "XGBClassifier",
        "LGBMRegressor",
        "LGBMClassifier",
        "CatBoostRegressor",
        "CatBoostClassifier",
    ]
)


def _is_tree_estimator(estimator: Any) -> bool:
    """Return True if *estimator* is a known tree-based sklearn-compatible model."""
    return type(estimator).__name__ in _TREE_TYPES


def _compute_shap_importances(
    estimator: Any, X_fit: pd.DataFrame, X_score: pd.DataFrame
) -> np.ndarray:
    """
    Fit *estimator* on ``X_fit`` / matching ``y_fit`` (already fitted externally),
    then compute mean-absolute SHAP importances on ``X_score``.

    The caller is responsible for passing an already-fitted estimator.
    Returns a 1-D array of shape ``(n_features,)``.
    """
    try:
        import shap
    except ImportError:
        raise ImportError(
            "The 'shap' library is required for method='shap'. " "Install with: pip install shap"
        )

    if _is_tree_estimator(estimator):
        explainer = shap.TreeExplainer(estimator)
        shap_values = explainer.shap_values(X_score)
    else:
        # KernelExplainer: use all training data as background
        explainer = shap.KernelExplainer(estimator.predict, X_fit)
        shap_values = explainer.shap_values(X_score)

    # Normalise to (samples × features) of absolute values
    shap_values = np.abs(shap_values)
    if isinstance(shap_values, list):
        # Old SHAP format: list of class arrays
        shap_values = np.mean(shap_values, axis=0)
    elif hasattr(shap_values, "ndim") and shap_values.ndim == 3:
        # New SHAP format (samples, features, classes): collapse classes axis
        shap_values = shap_values.mean(axis=2)

    shap_values = np.atleast_2d(shap_values)
    # Transpose if SHAP returned (features × samples) instead of (samples × features)
    if shap_values.shape[0] == X_score.shape[1] and shap_values.shape[1] != X_score.shape[1]:
        shap_values = shap_values.T

    return shap_values.mean(axis=0)


def _compute_permutation_importances(
    estimator: Any, X_score: pd.DataFrame, y_score: pd.Series, random_state: Optional[int]
) -> np.ndarray:
    """
    Compute permutation importances for a pre-fitted *estimator* on ``X_score`` / ``y_score``.
    Returns a 1-D array of shape ``(n_features,)``.
    """
    from sklearn.inspection import permutation_importance

    result = permutation_importance(
        estimator,
        X_score,
        y_score,
        n_repeats=5,
        random_state=random_state if random_state is not None else 0,
    )
    return result.importances_mean


def _compute_f_regression_importances(X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """
    Compute F-statistic importances via sklearn's f_regression.
    Returns a 1-D array of shape ``(n_features,)`` (NaN replaced with 0).
    """
    from sklearn.feature_selection import f_regression

    scores, _ = f_regression(X.values, y.values)
    scores = np.nan_to_num(scores, nan=0.0)
    return scores


class StepSelectFoldAwareImportance:
    """
    Leakage-safe feature selection using fold-aware importance computation.

    Replaces ``step_select_shap`` / ``step_select_permutation`` in tuning loops
    and backtests where computing importances on training data causes leakage.

    The step always computes importances on data the fitted estimator has **not**
    seen during fitting, ensuring that feature selection is not contaminated by
    in-sample overfitting.

    Args:
        outcome: Name of the outcome (target) column.
        method: Importance method — ``'permutation'`` (default), ``'shap'``, or
            ``'f_regression'``.
        guard: Leakage guard — ``'inner_cv'`` (default) or ``'holdout'``.
        n_splits: Number of inner CV splits when ``guard='inner_cv'`` (default 3).
        holdout_frac: Fraction of rows reserved as holdout when
            ``guard='holdout'`` (default 0.2).  Holdout is always the **last**
            rows (temporal ordering) — never a random subsample.
        threshold: Minimum importance score for a feature to be retained
            (default 0.0).  Ignored when ``n_features_to_select`` is set.
        n_features_to_select: If set, keep exactly this many top features
            (takes priority over ``threshold``).
        estimator: sklearn-compatible estimator.  Defaults to
            ``RandomForestRegressor(n_estimators=50, random_state=42)``.
            Ignored when ``method='f_regression'``.
        random_state: Random seed for reproducibility.

    Examples:
        >>> step = StepSelectFoldAwareImportance(outcome='y', method='f_regression', guard='inner_cv')
        >>> step = step.prep(X_train, y_train)
        >>> X_transformed = step.bake(X_test)

        >>> rec = recipe(data, "y ~ .").step_select_fold_aware_importance(
        ...     outcome='y', method='permutation', guard='holdout', holdout_frac=0.2
        ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    def __init__(
        self,
        outcome: str,
        method: str = "permutation",
        guard: str = "inner_cv",
        n_splits: int = 3,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        holdout_frac: float = 0.2,
        threshold: float = 0.0,
        n_features_to_select: Optional[int] = None,
        estimator: Optional[Any] = None,
        random_state: Optional[int] = None,
    ) -> None:
        if method not in ("permutation", "shap", "f_regression"):
            raise ValueError(
                f"method must be 'permutation', 'shap', or 'f_regression'; got {method!r}"
            )
        if guard not in ("inner_cv", "holdout"):
            raise ValueError(f"guard must be 'inner_cv' or 'holdout'; got {guard!r}")
        if not 0.0 < holdout_frac < 1.0:
            raise ValueError(f"holdout_frac must be in (0, 1); got {holdout_frac}")
        if n_splits < 2:
            raise ValueError(f"n_splits must be >= 2; got {n_splits}")

        self.outcome = outcome
        self.method = method
        self.guard = guard
        self.n_splits = n_splits
        self.cv_initial = cv_initial
        self.cv_assess = cv_assess
        self.cv_skip = cv_skip
        self.cv_slice_limit = cv_slice_limit
        self.cv_window = cv_window
        self.holdout_frac = holdout_frac
        self.threshold = threshold
        self.n_features_to_select = n_features_to_select
        self.estimator = estimator
        self.random_state = random_state

        # Set after prep()
        self._selected_features: Optional[List[str]] = None
        self._importances: Optional[dict] = None
        self._is_prepared: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_default_estimator(self) -> Any:
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=50, random_state=42)

    def _get_estimator(self) -> Any:
        return self.estimator if self.estimator is not None else self._get_default_estimator()

    def _maybe_fallback_to_permutation(self, estimator: Any) -> str:
        """Return the effective method, warning if SHAP needs a tree estimator."""
        if self.method == "shap" and not _is_tree_estimator(estimator):
            warnings.warn(
                f"step_select_fold_aware_importance: estimator "
                f"{type(estimator).__name__!r} is not tree-based. "
                "Falling back to 'permutation' importance instead of 'shap'. "
                "Pass a tree-based estimator (RandomForest, XGBoost, etc.) "
                "or use method='permutation' to silence this warning.",
                UserWarning,
                stacklevel=3,
            )
            return "permutation"
        return self.method

    def _compute_holdout_mask(self, X: pd.DataFrame, fold_ctx: Optional[Any]) -> pd.Series:
        """
        Returns a boolean Series: True = training rows, False = holdout rows.

        If ``fold_ctx`` provides an ``as_of_date`` and ``X`` has a
        DatetimeIndex, the holdout boundary is aligned to ``as_of_date``
        (vintage mode): rows with index <= as_of_date are training rows, rows
        with index > as_of_date are holdout rows.

        Otherwise falls back to the fixed-fraction approach: the last
        ``holdout_frac`` rows are treated as holdout.
        """
        if (
            fold_ctx is not None
            and getattr(fold_ctx, "as_of_date", None) is not None
            and pd.api.types.is_datetime64_any_dtype(X.index)
        ):
            # Vintage mode: holdout = rows AFTER as_of_date
            as_of = pd.Timestamp(fold_ctx.as_of_date)
            return pd.Series(X.index <= as_of, index=X.index)

        # Default: fixed-fraction holdout (last holdout_frac of rows)
        n = len(X)
        split_at = max(1, int(n * (1 - getattr(self, "holdout_frac", 0.2))))
        mask = pd.Series([True] * n, index=X.index)
        mask.iloc[split_at:] = False
        return mask

    def _select_features(self, feature_names: List[str], scores: np.ndarray) -> List[str]:
        """Apply threshold / n_features_to_select logic."""
        if self.n_features_to_select is not None:
            k = min(int(self.n_features_to_select), len(feature_names))
            if k < 1:
                raise ValueError(
                    f"n_features_to_select={self.n_features_to_select} produced 0 features."
                )
            top_idx = np.argsort(scores)[::-1][:k]
            return [feature_names[i] for i in top_idx]
        else:
            selected = [name for name, s in zip(feature_names, scores) if s > self.threshold]
            if len(selected) == 0:
                # Always keep at least the top feature to avoid empty data
                best_idx = int(np.argmax(scores))
                selected = [feature_names[best_idx]]
            return selected

    def _compute_importances_one_split(
        self,
        estimator: Any,
        X_fit: pd.DataFrame,
        y_fit: pd.Series,
        X_score: pd.DataFrame,
        y_score: pd.Series,
        effective_method: str,
    ) -> np.ndarray:
        """Fit estimator on X_fit/y_fit, then compute importances on X_score/y_score."""
        from sklearn.base import clone

        est = clone(estimator)
        est.fit(X_fit.values, y_fit.values)

        if effective_method == "shap":
            return _compute_shap_importances(est, X_fit, X_score)
        elif effective_method == "permutation":
            return _compute_permutation_importances(est, X_score, y_score, self.random_state)
        else:
            # f_regression: estimator not needed; computed on this split's data only
            return _compute_f_regression_importances(X_score, y_score)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectFoldAwareImportance":
        """
        Fit the step on training data.

        Computes importances on held-out data (never on the fit data), then
        selects features based on ``threshold`` or ``n_features_to_select``.

        Args:
            data: Full DataFrame including the outcome column.
            training: Unused; present for recipe framework compatibility.

        Returns:
            ``self`` (mutated in-place, no new object created).
        """
        # Read fold context (injected by PreparedRecipe.bake or tuning loops)
        fold_ctx = data.attrs.get("_fold_context")

        # Extract outcome from data
        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectFoldAwareImportance: outcome column '{self.outcome}' "
                "not found in data."
            )
        y = data[self.outcome]
        X = data

        # Drop outcome column from features if present
        feature_cols = [c for c in X.columns if c != self.outcome]
        feature_cols = [c for c in feature_cols if not pd.api.types.is_datetime64_any_dtype(X[c])]
        feature_cols_numeric = X[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        if len(feature_cols_numeric) == 0:
            raise ValueError("StepSelectFoldAwareImportance: no numeric predictor columns found.")

        X_feat = X[feature_cols_numeric].copy()
        # Align y index with X_feat
        y_aligned = y.loc[X_feat.index] if hasattr(y, "loc") else y

        estimator = self._get_estimator()
        effective_method = self._maybe_fallback_to_permutation(estimator)

        fold_importances: List[np.ndarray] = []

        if self.guard == "inner_cv":
            from py_recipes.utils.cv_utils import resolve_cv_splitter

            tscv = resolve_cv_splitter(
                cv_type="timeseries",
                n_splits=self.n_splits,
                step_name="StepSelectFoldAwareImportance",
                initial=getattr(self, "cv_initial", None),
                assess=getattr(self, "cv_assess", None),
                skip=getattr(self, "cv_skip", 0),
                slice_limit=getattr(self, "cv_slice_limit", None),
                cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
            )
            for train_idx, test_idx in tscv.split(X_feat):
                X_train_fold = X_feat.iloc[train_idx]
                y_train_fold = y_aligned.iloc[train_idx]
                X_test_fold = X_feat.iloc[test_idx]
                y_test_fold = y_aligned.iloc[test_idx]

                if len(X_train_fold) < 2 or len(X_test_fold) < 1:
                    continue

                if effective_method == "f_regression":
                    # f_regression only needs the score set
                    fold_imp = _compute_f_regression_importances(X_test_fold, y_test_fold)
                else:
                    fold_imp = self._compute_importances_one_split(
                        estimator,
                        X_train_fold,
                        y_train_fold,
                        X_test_fold,
                        y_test_fold,
                        effective_method,
                    )
                fold_importances.append(fold_imp)

        else:  # guard == 'holdout'
            # Compute holdout mask (True = train, False = holdout).
            # Uses as_of_date alignment when fold_ctx provides a vintage date
            # and X_feat has a DatetimeIndex; otherwise uses fixed-fraction.
            holdout_mask = self._compute_holdout_mask(X_feat, fold_ctx)

            X_train_ho = X_feat.loc[holdout_mask]
            y_train_ho = y_aligned.loc[holdout_mask]
            X_test_ho = X_feat.loc[~holdout_mask]
            y_test_ho = y_aligned.loc[~holdout_mask]

            n_train = len(X_train_ho)
            if n_train < 2:
                raise ValueError(
                    f"holdout split leaves only {n_train} training row(s) — too few "
                    "to fit an estimator. Adjust holdout_frac or as_of_date."
                )

            if effective_method == "f_regression":
                fold_imp = _compute_f_regression_importances(X_test_ho, y_test_ho)
            else:
                fold_imp = self._compute_importances_one_split(
                    estimator, X_train_ho, y_train_ho, X_test_ho, y_test_ho, effective_method
                )
            fold_importances.append(fold_imp)

        if len(fold_importances) == 0:
            raise ValueError(
                "StepSelectFoldAwareImportance: no valid CV folds produced — "
                "dataset may be too small for the requested n_splits."
            )

        avg_importances = np.mean(np.vstack(fold_importances), axis=0)
        selected = self._select_features(feature_cols_numeric, avg_importances)

        self._importances = {
            col: float(score) for col, score in zip(feature_cols_numeric, avg_importances)
        }
        self._selected_features = selected
        self._is_prepared = True
        return self

    def bake(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature selection to *X*.

        Args:
            X: DataFrame to transform (may or may not include the outcome column).

        Returns:
            Filtered DataFrame containing only selected feature columns plus the
            outcome column (if present in *X*).

        Raises:
            NotFittedError: if ``prep`` has not been called yet.
        """
        if not self._is_prepared or self._selected_features is None:
            raise NotFittedError(
                "This StepSelectFoldAwareImportance instance has not been fitted yet. "
                "Call prep() before bake()."
            )

        cols_to_keep = list(self._selected_features)

        # Re-include outcome column when present in X
        if self.outcome in X.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        present = [c for c in cols_to_keep if c in X.columns]
        return X[present].copy()
