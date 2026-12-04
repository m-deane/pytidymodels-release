"""
Time-series CV-aligned feature selection step.

StepSelectTsCv selects features using fold importances aligned to an external
CV object (TimeSeriesCV, VintageCV, or any sklearn-compatible splitter).  This
prevents point-in-time leakage that occurs when standard selection steps fit
importance on future data relative to a fold boundary.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Any
import warnings

import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Helper: extract train/test integer indices from a single split object
# ---------------------------------------------------------------------------


def _get_indices(split, X: pd.DataFrame):
    """
    Extract (train_indices, test_indices) as integer positional arrays from a
    split object.

    Supports three conventions:

    1.  sklearn-style tuples: ``(train_idx, test_idx)`` — elements that are
        already arrays/sequences of integers.
    2.  py_rsample RSplit / VintageRSplit — objects exposing ``.training()``
        and ``.testing()`` that return DataFrames.  The positional indices are
        recovered by matching the DataFrame index against ``X.index``.
    3.  Objects with ``.split`` attribute (RSplit wraps a ``Split``).
    """
    # Case 1: already a 2-tuple (sklearn splitter yields these)
    if isinstance(split, tuple) and len(split) == 2:
        return np.asarray(split[0]), np.asarray(split[1])

    # Case 2: py_rsample RSplit / VintageRSplit
    if hasattr(split, "training") and hasattr(split, "testing"):
        train_df = split.training()
        test_df = split.testing()
        # Map DataFrame labels to positional integers in X
        train_idx = np.where(X.index.isin(train_df.index))[0]
        test_idx = np.where(X.index.isin(test_df.index))[0]
        return train_idx, test_idx

    raise TypeError(
        f"Cannot extract train/test indices from split object of type "
        f"{type(split).__name__}.  Expected a 2-tuple or an RSplit/VintageRSplit."
    )


# ---------------------------------------------------------------------------
# Helper: iterate over CV splits in a uniform way
# ---------------------------------------------------------------------------


def _iter_splits(cv, X: pd.DataFrame, y: pd.Series):
    """
    Yield (train_idx, test_idx) integer arrays for every fold in ``cv``.

    Handles:

    * sklearn-style splitters that expose ``.split(X, y)``
    * py_rsample ``TimeSeriesCV`` / ``VintageCV`` objects that are plain
      iterables of RSplit/VintageRSplit (no ``.split`` method required).
    """
    # Prefer sklearn-compatible .split(X, y) — works for TimeSeriesCV too if
    # the class ever gains that method.
    if hasattr(cv, "split") and callable(cv.split):
        try:
            for fold in cv.split(X, y):
                yield _get_indices(fold, X)
            return
        except TypeError:
            # Might need only X (no y parameter accepted)
            pass
        try:
            for fold in cv.split(X):
                yield _get_indices(fold, X)
            return
        except Exception:
            pass  # fall through to iterable path

    # Fall back: treat cv as a plain iterable of split objects (RSplit etc.)
    try:
        for split in cv:
            yield _get_indices(split, X)
    except TypeError as exc:
        raise TypeError(
            f"Cannot iterate over CV object of type {type(cv).__name__}.  "
            f"Expected an iterable of splits or an object with a .split() method."
        ) from exc


# ---------------------------------------------------------------------------
# Importance computation helpers
# ---------------------------------------------------------------------------


def _compute_f_regression(X_train, y_train, X_test, y_test, feature_names):
    """Return a dict {feature: importance} using f_regression on the test fold."""
    from sklearn.feature_selection import f_regression

    # f_regression works on the test fold: tests each feature against y_test
    if len(X_test) < 2:
        return {f: 0.0 for f in feature_names}
    F_stats, _ = f_regression(X_test, y_test)
    # Replace NaN/inf with 0
    F_stats = np.nan_to_num(F_stats, nan=0.0, posinf=0.0, neginf=0.0)
    return dict(zip(feature_names, F_stats))


def _compute_permutation(estimator, X_train, y_train, X_test, y_test, feature_names, random_state):
    """Return a dict {feature: importance} using permutation importance."""
    from sklearn.inspection import permutation_importance

    est = _clone_and_fit(estimator, X_train, y_train)
    if len(X_test) < 2:
        return {f: 0.0 for f in feature_names}
    result = permutation_importance(
        est,
        X_test,
        y_test,
        n_repeats=5,
        random_state=random_state,
    )
    importances = np.maximum(result.importances_mean, 0.0)
    return dict(zip(feature_names, importances))


def _compute_shap(estimator, X_train, y_train, X_test, y_test, feature_names, random_state):
    """Return a dict {feature: importance} using SHAP (|mean shap value|)."""
    try:
        import shap
    except ImportError:
        warnings.warn(
            "shap is not installed; falling back to permutation importance. "
            "Install with: pip install shap",
            UserWarning,
            stacklevel=5,
        )
        return _compute_permutation(
            estimator, X_train, y_train, X_test, y_test, feature_names, random_state
        )

    est = _clone_and_fit(estimator, X_train, y_train)

    # Determine if tree-based
    _tree_types = (
        "RandomForest",
        "GradientBoosting",
        "DecisionTree",
        "ExtraTrees",
        "XGB",
        "LGB",
        "CatBoost",
    )
    is_tree = any(t in type(est).__name__ for t in _tree_types)

    try:
        if is_tree:
            explainer = shap.TreeExplainer(est)
            shap_values = explainer.shap_values(X_test)
        else:
            explainer = shap.Explainer(est, X_train)
            shap_values = explainer(X_test).values
    except Exception as exc:  # noqa: BLE001
        warnings.warn(
            f"SHAP computation failed ({exc}); falling back to permutation importance.",
            UserWarning,
            stacklevel=5,
        )
        return _compute_permutation(
            estimator, X_train, y_train, X_test, y_test, feature_names, random_state
        )

    sv = np.asarray(shap_values)
    # Handle 3-D array (multi-class classifiers): average over classes
    if sv.ndim == 3:
        sv = sv.mean(axis=2)
    importances = np.abs(sv).mean(axis=0)
    return dict(zip(feature_names, importances))


def _clone_and_fit(estimator, X_train, y_train):
    """Clone and fit estimator; return fitted clone."""
    from sklearn.base import clone as sk_clone

    est = sk_clone(estimator)
    est.fit(X_train, y_train)
    return est


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------


@dataclass
class StepSelectTsCv:
    """
    Feature selection aligned to an external time-series CV object.

    Standard feature selection steps (e.g. permutation importance on a fixed
    split) can introduce point-in-time leakage when the outer pipeline uses
    VintageCV or time_series_cv: importances are computed on data that would
    be "in the future" relative to certain fold boundaries.

    StepSelectTsCv accepts a CV object and evaluates feature importances on
    each fold's *test* window using only train data from that fold's *train*
    window, then averages across folds.  This keeps selection and modelling
    folds in perfect temporal alignment.

    Parameters
    ----------
    outcome : str
        Name of the outcome column.
    cv : iterable
        Any sklearn-compatible splitter that yields ``(train_idx, test_idx)``
        tuples from ``.split(X, y)`` **or** a py_rsample ``TimeSeriesCV`` /
        ``VintageCV`` object (iterable of RSplit / VintageRSplit).
    importance_method : {"permutation", "f_regression", "shap"}, default "permutation"
        How to compute per-fold feature importances:

        * ``"f_regression"``  — fast univariate F-statistic (no estimator needed).
        * ``"permutation"``   — permutation importance via ``sklearn.inspection``.
        * ``"shap"``          — SHAP absolute mean values; falls back to
          permutation if ``shap`` is not installed.
    threshold : float, default 0.0
        Keep features whose mean fold importance > threshold.
    n_features_to_select : int or None, default None
        If set, keep the top-N features by mean importance (overrides ``threshold``).
    estimator : sklearn estimator or None
        Estimator for permutation / SHAP methods.  Defaults to
        ``RandomForestRegressor(n_estimators=50, random_state=0)``.
    columns : list[str], callable, or None
        Candidate feature columns.  If None, all numeric non-outcome columns
        are used.
    skip : bool, default False
        If True, bake() is a no-op (pass-through).
    id : str or None
        Optional identifier for this step.
    random_state : int or None, default None
        Random seed passed to estimators and permutation importance.

    Examples
    --------
    >>> from py_rsample import time_series_cv
    >>> cv = time_series_cv(data=df, date_column="date", initial=50, assess=10)
    >>> rec = recipe("y ~ .").step_select_ts_cv(outcome="y", cv=cv,
    ...                                          importance_method="f_regression",
    ...                                          n_features_to_select=5)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    cv: Any
    importance_method: str = "permutation"
    threshold: float = 0.0
    n_features_to_select: Optional[int] = None
    estimator: Optional[Any] = None
    columns: Union[None, str, List[str]] = None
    skip: bool = False
    id: Optional[str] = None
    random_state: Optional[int] = None

    # ---- mutable prepared state (not part of __init__ signature) ----------
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _mean_importances: dict = field(default_factory=dict, init=False, repr=False)
    _is_fitted: bool = field(default=False, init=False, repr=False)

    # -----------------------------------------------------------------------

    def __post_init__(self):
        valid = {"permutation", "f_regression", "shap"}
        if self.importance_method not in valid:
            raise ValueError(
                f"importance_method must be one of {valid}, " f"got {self.importance_method!r}"
            )
        if self.n_features_to_select is not None and self.n_features_to_select < 1:
            raise ValueError(f"n_features_to_select must be >= 1, got {self.n_features_to_select}")

    # -----------------------------------------------------------------------
    # prep
    # -----------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Compute CV-fold-aligned feature importances and select features.

        Parameters
        ----------
        data : pd.DataFrame
            Training data (must include ``outcome`` column).
        training : bool
            If False, returns self unchanged (no-op).

        Returns
        -------
        self (in-place mutation of the prepared clone)
        """
        if self.skip or not training:
            return self

        # ---- resolve candidate columns ------------------------------------
        if self.columns is None:
            feature_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif callable(self.columns):
            feature_cols = [c for c in self.columns(data) if c != self.outcome]
        elif isinstance(self.columns, str):
            feature_cols = [self.columns]
        else:
            feature_cols = [c for c in self.columns if c != self.outcome]

        if len(feature_cols) == 0:
            warnings.warn(
                "StepSelectTsCv: no numeric predictor columns found; " "all columns will be kept.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            # Keep everything that's not the outcome
            prepared._selected_features = [c for c in data.columns if c != self.outcome]
            prepared._is_fitted = True
            return prepared

        # ---- build default estimator if needed ---------------------------
        estimator = self.estimator
        if estimator is None and self.importance_method != "f_regression":
            from sklearn.ensemble import RandomForestRegressor

            rs = self.random_state if self.random_state is not None else 0
            estimator = RandomForestRegressor(n_estimators=50, random_state=rs)

        X_full = data[feature_cols].copy()
        y_full = data[self.outcome].copy()

        # ---- accumulate importances across folds -------------------------
        fold_importances: List[dict] = []
        n_folds = 0

        for train_idx, test_idx in _iter_splits(self.cv, X_full, y_full):
            if len(train_idx) == 0 or len(test_idx) == 0:
                continue

            X_tr = X_full.iloc[train_idx].values.astype(float)
            y_tr = y_full.iloc[train_idx].values.astype(float)
            X_te = X_full.iloc[test_idx].values.astype(float)
            y_te = y_full.iloc[test_idx].values.astype(float)

            # Drop rows with NaN
            tr_mask = ~(np.isnan(X_tr).any(axis=1) | np.isnan(y_tr))
            te_mask = ~(np.isnan(X_te).any(axis=1) | np.isnan(y_te))
            X_tr, y_tr = X_tr[tr_mask], y_tr[tr_mask]
            X_te, y_te = X_te[te_mask], y_te[te_mask]

            if len(X_tr) < 2 or len(X_te) < 2:
                continue

            try:
                if self.importance_method == "f_regression":
                    imp = _compute_f_regression(X_tr, y_tr, X_te, y_te, feature_cols)
                elif self.importance_method == "permutation":
                    imp = _compute_permutation(
                        estimator, X_tr, y_tr, X_te, y_te, feature_cols, self.random_state
                    )
                else:  # shap
                    imp = _compute_shap(
                        estimator, X_tr, y_tr, X_te, y_te, feature_cols, self.random_state
                    )
                fold_importances.append(imp)
                n_folds += 1
            except Exception as exc:  # noqa: BLE001
                warnings.warn(
                    f"StepSelectTsCv: fold {n_folds + 1} importance computation "
                    f"failed ({exc}); skipping fold.",
                    UserWarning,
                    stacklevel=2,
                )

        if n_folds == 0:
            warnings.warn(
                "StepSelectTsCv: no valid folds could be processed.  " "All features will be kept.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            prepared._selected_features = feature_cols
            prepared._is_fitted = True
            return prepared

        # ---- average importances -----------------------------------------
        mean_imp = {}
        for feat in feature_cols:
            vals = [fi.get(feat, 0.0) for fi in fold_importances]
            mean_imp[feat] = float(np.mean(vals))

        # ---- select features ---------------------------------------------
        if self.n_features_to_select is not None:
            n = min(int(self.n_features_to_select), len(feature_cols))
            sorted_feats = sorted(mean_imp, key=lambda f: mean_imp[f], reverse=True)
            selected = sorted_feats[:n]
        else:
            selected = [f for f, v in mean_imp.items() if v > self.threshold]
            if len(selected) == 0:
                # Fall back: keep the single best feature to avoid zero selection
                best = max(mean_imp, key=lambda f: mean_imp[f])
                warnings.warn(
                    f"StepSelectTsCv: no features exceeded threshold={self.threshold}. "
                    f"Keeping the best feature: '{best}'.",
                    UserWarning,
                    stacklevel=2,
                )
                selected = [best]

        # ---- store prepared state in a clone -----------------------------
        prepared = replace(self)
        prepared._selected_features = selected
        prepared._mean_importances = mean_imp
        prepared._is_fitted = True
        return prepared

    # -----------------------------------------------------------------------
    # bake
    # -----------------------------------------------------------------------

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature selection by returning only the selected columns.

        Also preserves the outcome column when present.

        Parameters
        ----------
        data : pd.DataFrame

        Returns
        -------
        pd.DataFrame with selected columns (+ outcome if present)

        Raises
        ------
        NotFittedError
            If ``prep`` has not been called yet.
        """
        from sklearn.exceptions import NotFittedError

        if self.skip:
            return data

        if not self._is_fitted:
            raise NotFittedError("StepSelectTsCv is not fitted.  Call prep() before bake().")

        cols_to_keep = list(self._selected_features)

        # Always preserve the outcome column when it is present in the data
        if self.outcome in data.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        # Filter to columns that actually exist in this data
        available = [c for c in cols_to_keep if c in data.columns]
        return data[available].copy()
