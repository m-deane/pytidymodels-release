"""
Model-type-aware automatic feature selection.

StepSelectForModel inspects a ``model_type`` string and automatically routes
to the most appropriate selection strategy:

- Tree/boosting models  → RF permutation importance (top_n features)
- Linear/GLM models     → iterative VIF removal (threshold=5.0)
- Time-series models    → ADF stationarity filter (p_value_threshold=0.05)
- Neural/SVM/KNN models → top-N F-regression score (sklearn f_regression)
- Unknown model_type    → pass-through (no selection, warning emitted)
"""

from dataclasses import dataclass, field, replace
from typing import Any, List, Optional, Union, Callable
import warnings

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Model-type routing tables
# ---------------------------------------------------------------------------

_TREE_MODELS = frozenset(
    {
        "rand_forest",
        "boost_tree",
        "decision_tree",
        "bag_tree",
        "extra_trees",
        "causal_forest",
        "rule_fit",
    }
)

_LINEAR_MODELS = frozenset(
    {
        "linear_reg",
        "poisson_reg",
        "gen_additive_mod",
        "pls",
        "mars",
        "lm_boost",
        "panel_reg",
        "recursive_reg",
        "window_reg",
    }
)

_TS_MODELS = frozenset(
    {
        "arima_reg",
        "prophet_reg",
        "exp_smoothing",
        "theta_reg",
        "tbats_reg",
        "neural_prophet_reg",
        "stl_reg",
        "croston_reg",
        "seasonal_reg",
        "arima_boost",
        "prophet_boost",
        "hybrid_model",
        "stl_boost",
        "ets_boost",
        "gam_boost",
        "varmax_reg",
    }
)

_NEURAL_MODELS = frozenset(
    {
        "mlp",
        "svm_rbf",
        "svm_linear",
        "svm_poly",
        "nearest_neighbor",
    }
)


def _route(model_type: str) -> str:
    """Return the strategy string for a given model_type."""
    if model_type in _TREE_MODELS:
        return "tree"
    if model_type in _LINEAR_MODELS:
        return "linear"
    if model_type in _TS_MODELS:
        return "timeseries"
    if model_type in _NEURAL_MODELS:
        return "neural"
    return "passthrough"


# ---------------------------------------------------------------------------
# VIF helper (R²-based, no statsmodels dependency)
# ---------------------------------------------------------------------------


def _compute_vif_r2(X_arr: np.ndarray, feature_idx: int) -> float:
    """
    Compute VIF for feature at ``feature_idx`` using R² from linear regression.

    VIF_i = 1 / (1 - R²_i) where R²_i is the R² of regressing feature i on
    all other features.  Returns 1e9 on near-perfect multicollinearity.
    """
    from sklearn.linear_model import LinearRegression

    n_features = X_arr.shape[1]
    if n_features < 2:
        return 1.0

    y_i = X_arr[:, feature_idx]
    X_other = np.delete(X_arr, feature_idx, axis=1)

    try:
        lr = LinearRegression(fit_intercept=True)
        lr.fit(X_other, y_i)
        y_pred = lr.predict(X_other)
        ss_res = np.sum((y_i - y_pred) ** 2)
        ss_tot = np.sum((y_i - np.mean(y_i)) ** 2)
        if ss_tot < 1e-14:
            # Constant feature → not collinear; VIF = 1
            return 1.0
        r2 = 1.0 - ss_res / ss_tot
        r2 = max(0.0, min(r2, 1.0 - 1e-10))  # clamp to [0, 1)
        return 1.0 / (1.0 - r2)
    except Exception:
        return 1e9


# ---------------------------------------------------------------------------
# Estimator coercion (G7): accept a sklearn estimator OR a parsnip ModelSpec
# ---------------------------------------------------------------------------


def _is_sklearn_estimator(obj: Any) -> bool:
    """Duck-type check: a fittable estimator exposing ``fit`` (and predict)."""
    if obj is None:
        return False
    try:
        from sklearn.base import BaseEstimator

        if isinstance(obj, BaseEstimator):
            return True
    except Exception:
        pass
    return callable(getattr(obj, "fit", None)) and callable(getattr(obj, "predict", None))


def _is_model_spec(obj: Any) -> bool:
    """Duck-type check for a parsnip ModelSpec (has ``model_type`` + ``engine``)."""
    return (
        obj is not None
        and hasattr(obj, "model_type")
        and hasattr(obj, "engine")
        and not _is_sklearn_estimator(obj)
    )


def _coerce_estimator(estimator: Any) -> Any:
    """
    Coerce ``estimator`` into a sklearn-compatible regressor for the tree path.

    Accepts EITHER:
    - a sklearn estimator (returned as-is via ``clone`` so the step never
      mutates a shared instance), OR
    - a parsnip ``ModelSpec`` (coerced to an equivalent sklearn estimator).

    For a ModelSpec, only tree/forest specs are coerced (the tree path uses
    impurity importances). Raw / time-series specs cannot supply
    ``feature_importances_`` and raise a clear, actionable ``ValueError``.

    Returns ``None`` when ``estimator`` is ``None`` (caller falls back to the
    built-in default).
    """
    if estimator is None:
        return None

    # --- Already a sklearn estimator: clone to avoid mutating caller state ---
    if _is_sklearn_estimator(estimator):
        try:
            from sklearn.base import clone

            return clone(estimator)
        except Exception:
            # Non-clonable (e.g. a bare callable) — use as provided.
            return estimator

    # --- Parsnip ModelSpec: coerce to a sklearn estimator --------------------
    if _is_model_spec(estimator):
        model_type = getattr(estimator, "model_type", None)
        args = dict(getattr(estimator, "args", {}) or {})

        # Map a small set of tree/forest spec types to sklearn equivalents.
        if model_type in ("rand_forest", "extra_trees", "bag_tree"):
            from sklearn.ensemble import RandomForestRegressor

            n_estimators = int(args.get("trees", args.get("n_estimators", 50)) or 50)
            return RandomForestRegressor(n_estimators=n_estimators, random_state=0, n_jobs=1)
        if model_type == "decision_tree":
            from sklearn.tree import DecisionTreeRegressor

            max_depth = args.get("tree_depth", args.get("max_depth", None))
            return DecisionTreeRegressor(max_depth=max_depth if max_depth else None, random_state=0)
        if model_type in ("boost_tree",):
            # Gradient boosting exposes feature_importances_ too.
            from sklearn.ensemble import GradientBoostingRegressor

            n_estimators = int(args.get("trees", args.get("n_estimators", 100)) or 100)
            return GradientBoostingRegressor(n_estimators=n_estimators, random_state=0)

        raise ValueError(
            f"StepSelectForModel: cannot coerce ModelSpec(model_type='{model_type}') "
            "to a sklearn estimator for the tree-importance path. Pass a "
            "tree/forest spec ('rand_forest', 'extra_trees', 'bag_tree', "
            "'decision_tree', 'boost_tree') or a sklearn estimator exposing "
            "'feature_importances_', or omit 'estimator' to use the built-in "
            "RandomForestRegressor default."
        )

    raise TypeError(
        "StepSelectForModel: 'estimator' must be a sklearn estimator (with "
        "fit/predict) or a parsnip ModelSpec (with model_type/engine); got "
        f"{type(estimator).__name__}."
    )


# ---------------------------------------------------------------------------
# Main step class
# ---------------------------------------------------------------------------


@dataclass
class StepSelectForModel:
    """
    Model-type-aware automatic feature selection.

    Inspects ``model_type`` and applies the appropriate selection strategy:

    - ``'rand_forest'``, ``'boost_tree'``, ``'decision_tree'``, ``'bag_tree'``,
      ``'extra_trees'``, ``'causal_forest'``, ``'rule_fit'``
      → RF permutation importance (n_estimators=50, keep top ``top_n`` features)

    - ``'linear_reg'``, ``'poisson_reg'``, ``'gen_additive_mod'``, ``'pls'``,
      ``'mars'``, ``'lm_boost'``, ``'panel_reg'``, ``'recursive_reg'``,
      ``'window_reg'``
      → iterative VIF removal (threshold = ``vif_threshold``, default 5.0)

    - ``'arima_reg'``, ``'prophet_reg'``, ``'exp_smoothing'``, ``'theta_reg'``,
      ``'tbats_reg'``, ``'neural_prophet_reg'``, ``'stl_reg'``,
      ``'croston_reg'``, ``'seasonal_reg'``, ``'arima_boost'``,
      ``'prophet_boost'``, ``'hybrid_model'``, ``'stl_boost'``, ``'ets_boost'``,
      ``'gam_boost'``, ``'varmax_reg'``
      → ADF stationarity filter (keep features where p-value ≤ ``adf_p_threshold``)

    - ``'mlp'``, ``'svm_rbf'``, ``'svm_linear'``, ``'svm_poly'``,
      ``'nearest_neighbor'``
      → top-N F-regression score (sklearn ``f_regression``, keep top ``top_n``)

    - Unknown model_type → pass-through (all features kept, warning emitted)

    Parameters
    ----------
    outcome : str
        Name of the target column.
    model_type : str
        Model type string (e.g. ``'rand_forest'``, ``'linear_reg'``).
    top_n : int, default=20
        Maximum number of features to keep for the tree and neural paths.
    vif_threshold : float, default=5.0
        VIF threshold for the linear path; features with VIF > threshold are
        iteratively removed.
    adf_p_threshold : float, default=0.05
        ADF p-value threshold for the time-series path; features with p-value
        > threshold (non-stationary) are dropped.  If all features are
        non-stationary, all are kept (with a warning).
    columns : list of str or None, default=None
        Explicit list of candidate feature columns.  When ``None``, all
        numeric columns except ``outcome`` are used.
    skip : bool, default=False
        When ``True``, ``bake()`` is a no-op.
    id : str or None, default=None
        Optional unique identifier for this step.

    Attributes
    ----------
    _strategy : str
        Which path was taken: ``'tree'``, ``'linear'``, ``'timeseries'``,
        ``'neural'``, or ``'passthrough'``.
    _selected_features : list of str
        Features retained after ``prep()``.
    _selection_info : dict
        Introspection dictionary whose keys depend on strategy:
        - tree: ``{'importances': {feat: float}}``
        - linear: ``{'vif_removed': [feat, ...]}``
        - timeseries: ``{'adf_pvalues': {feat: float}}``
        - neural: ``{'f_scores': {feat: float}}``
        - passthrough: ``{}``

    Examples
    --------
    >>> from py_recipes.steps.model_coupling import StepSelectForModel
    >>> step = StepSelectForModel(outcome="y", model_type="rand_forest", top_n=10)
    >>> fitted = step.prep(train_df)
    >>> result = fitted.bake(train_df)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    model_type: str
    top_n: int = 20
    vif_threshold: float = 5.0
    adf_p_threshold: float = 0.05
    columns: Optional[List[str]] = None
    estimator: Any = None
    skip: bool = False
    id: Optional[str] = None

    # Internal fitted state (not part of __init__)
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _strategy: str = field(default="", init=False, repr=False)
    _selection_info: dict = field(default_factory=dict, init=False, repr=False)
    _is_fitted: bool = field(default=False, init=False, repr=False)

    # -----------------------------------------------------------------------
    # Column resolution
    # -----------------------------------------------------------------------

    def _resolve_columns(self, data: pd.DataFrame) -> List[str]:
        """Return candidate feature columns (excludes outcome and datetimes)."""
        if self.columns is not None:
            if callable(self.columns):
                return self.columns(data)
            elif isinstance(self.columns, str):
                return [self.columns]
            else:
                return list(self.columns)

        candidates = (
            data.select_dtypes(exclude=["datetime64", "datetimetz"])
            .select_dtypes(include=[np.number])
            .columns.tolist()
        )
        if self.outcome in candidates:
            candidates.remove(self.outcome)
        return candidates

    # -----------------------------------------------------------------------
    # Strategy implementations
    # -----------------------------------------------------------------------

    def _prep_tree(self, X: pd.DataFrame, y: np.ndarray, feature_cols: List[str]):
        """Tree impurity importance → keep top_n features.

        Uses ``self.estimator`` when supplied (a sklearn estimator OR a parsnip
        ModelSpec, coerced via ``_coerce_estimator``); otherwise falls back to
        the built-in ``RandomForestRegressor(n_estimators=50)``.
        """
        est = _coerce_estimator(self.estimator)
        if est is None:
            from sklearn.ensemble import RandomForestRegressor

            est = RandomForestRegressor(n_estimators=50, random_state=0, n_jobs=1)

        est.fit(X[feature_cols].values, y)

        if not hasattr(est, "feature_importances_"):
            raise ValueError(
                "StepSelectForModel (tree path): the supplied estimator "
                f"({type(est).__name__}) does not expose 'feature_importances_' "
                "after fitting. Pass a tree/forest estimator (RandomForest, "
                "GradientBoosting, DecisionTree, etc.) or omit 'estimator'."
            )

        importances = dict(zip(feature_cols, est.feature_importances_))

        # Sort descending and keep top_n
        ranked = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
        selected = [feat for feat, _ in ranked[: self.top_n]]
        info = {"importances": importances}
        return selected, info

    def _prep_linear(self, X: pd.DataFrame, y: np.ndarray, feature_cols: List[str]):
        """Iterative VIF removal; keep features with VIF ≤ vif_threshold."""
        remaining = list(feature_cols)
        removed: List[str] = []

        while len(remaining) > 1:
            X_arr = X[remaining].values

            vifs = {}
            for i, feat in enumerate(remaining):
                vifs[feat] = _compute_vif_r2(X_arr, i)

            max_feat = max(vifs, key=lambda f: vifs[f])
            max_vif = vifs[max_feat]

            if max_vif <= self.vif_threshold:
                break

            remaining.remove(max_feat)
            removed.append(max_feat)

        info = {"vif_removed": removed}
        return remaining, info

    def _prep_timeseries(self, X: pd.DataFrame, y: np.ndarray, feature_cols: List[str]):
        """ADF stationarity filter; keep features where p-value ≤ adf_p_threshold."""
        from statsmodels.tsa.stattools import adfuller

        adf_pvalues: dict = {}
        selected: List[str] = []

        for feat in feature_cols:
            series = X[feat].dropna().to_numpy()
            if len(series) < 4:
                # Too short for ADF; keep the feature
                adf_pvalues[feat] = 0.0
                selected.append(feat)
                continue
            try:
                result = adfuller(series, autolag="AIC")
                pval = float(result[1])
            except Exception:
                # ADF failed; keep the feature
                pval = 0.0
            adf_pvalues[feat] = pval
            if pval <= self.adf_p_threshold:
                selected.append(feat)

        # Fallback: if nothing is stationary, keep all features
        if not selected:
            warnings.warn(
                f"StepSelectForModel (timeseries): no features passed the ADF "
                f"stationarity test (p ≤ {self.adf_p_threshold}). "
                f"Keeping all {len(feature_cols)} features.",
                UserWarning,
                stacklevel=4,
            )
            selected = list(feature_cols)

        info = {"adf_pvalues": adf_pvalues}
        return selected, info

    def _prep_neural(self, X: pd.DataFrame, y: np.ndarray, feature_cols: List[str]):
        """Top-N F-regression score (linear MI proxy)."""
        from sklearn.feature_selection import f_regression

        X_arr = X[feature_cols].values
        f_scores, _ = f_regression(X_arr, y)

        f_map = dict(zip(feature_cols, f_scores))

        # Sort descending; keep top_n
        ranked = sorted(f_map.items(), key=lambda kv: kv[1], reverse=True)
        selected = [feat for feat, _ in ranked[: self.top_n]]
        info = {"f_scores": f_map}
        return selected, info

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectForModel":
        """
        Fit the step on *data*.

        Parameters
        ----------
        data : pd.DataFrame
            Training data containing predictor and outcome columns.
        training : bool
            When ``False`` this is a no-op (returns ``self`` unchanged).

        Returns
        -------
        StepSelectForModel
            A new fitted instance (dataclass replace pattern).
        """
        if not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectForModel: outcome column '{self.outcome}' not found in data. "
                f"Available columns: {list(data.columns)}"
            )

        feature_cols = self._resolve_columns(data)

        if not feature_cols:
            warnings.warn(
                "StepSelectForModel: no candidate feature columns found; " "keeping all columns.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", [])
            object.__setattr__(prepared, "_strategy", "passthrough")
            object.__setattr__(prepared, "_selection_info", {})
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        # Build clean X / y (drop NaN rows for fitting)
        all_cols = feature_cols + [self.outcome]
        clean = data[all_cols].dropna()
        X = clean[feature_cols]
        y = clean[self.outcome].to_numpy()

        strategy = _route(self.model_type)

        if strategy == "tree":
            selected, info = self._prep_tree(X, y, feature_cols)
        elif strategy == "linear":
            selected, info = self._prep_linear(X, y, feature_cols)
        elif strategy == "timeseries":
            selected, info = self._prep_timeseries(X, y, feature_cols)
        elif strategy == "neural":
            selected, info = self._prep_neural(X, y, feature_cols)
        else:
            # Passthrough
            warnings.warn(
                f"StepSelectForModel: unknown model_type '{self.model_type}', "
                f"passing through all features.",
                UserWarning,
                stacklevel=2,
            )
            selected = list(feature_cols)
            info = {}

        prepared = replace(self)
        object.__setattr__(prepared, "_selected_features", selected)
        object.__setattr__(prepared, "_strategy", strategy)
        object.__setattr__(prepared, "_selection_info", info)
        object.__setattr__(prepared, "_is_fitted", True)
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted selection to *data*.

        The outcome column is always retained if present.  Drops all
        candidate feature columns that were not selected during ``prep()``.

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
                "StepSelectForModel has not been fitted. " "Call prep() before bake()."
            )

        result = data.copy()

        # All candidate columns evaluated during prep (superset of _selected_features)
        candidate_cols = self._resolve_columns(data)

        # Drop candidates that were not selected
        cols_to_drop = [
            c for c in candidate_cols if c not in self._selected_features and c in result.columns
        ]
        if cols_to_drop:
            result = result.drop(columns=cols_to_drop)

        return result
