"""
Supervised filter-based feature selection steps.

These steps use statistical tests and machine learning techniques to score and rank
features based on their relationship with the outcome variable. Based on R's filtro package.

Selection: give a count rule (``top_n`` or ``top_p``) and/or a ``threshold``
cutoff. When both are given, ``combine="and"`` (default) keeps the features
that are in the top count AND pass the cutoff (filtro ``num_terms + cutoff``);
``combine="or"`` keeps the union. ``top_n`` / ``top_p`` / ``threshold`` accept
``tune()`` (auto-discovered by ``tune_random`` as ``recipe_{index}_{field}``).

Every prepared step exposes ``scores_``: a tidy DataFrame with columns
``variable``, ``score``, ``rank`` (1 = best) and ``selected``. Higher scores are
better for every filter. By default the outcome and datetime columns are never
scored.
"""

import warnings
from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.metrics import roc_auc_score
from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit, resolve_cv_splitter

_COMBINE_MODES = ("and", "or")


def _is_discrete(values) -> bool:
    """True for categorical, object and string data.

    ``is_object_dtype`` misses pandas' ``string`` dtype (the default for text in
    pandas 3), which made the classification filters score text as numbers.
    """
    dtype = getattr(values, "dtype", values)
    return (
        isinstance(dtype, pd.CategoricalDtype)
        or pd.api.types.is_object_dtype(dtype)
        or pd.api.types.is_string_dtype(dtype)
    )


def _is_tune_marker(value: Any) -> bool:
    """True for a ``py_tune.tune()`` placeholder (duck-typed; recipes must not import tune)."""
    return type(value).__name__ == "TuneParameter"


def _validate_selection_args(step) -> None:
    """Validate the count (top_n / top_p) and cutoff (threshold) selection arguments.

    A count rule (``top_n`` or ``top_p``, never both) and a ``threshold`` cutoff
    may be combined; ``combine`` decides how (``"and"`` = intersection, the
    filtro ``num_terms + cutoff`` semantics; ``"or"`` = union). ``tune()``
    placeholders on ``top_n`` / ``top_p`` / ``threshold`` are accepted here and
    must be finalized (e.g. by ``tune_grid``) before ``prep``.
    """
    has_threshold = step.threshold is not None
    has_n = step.top_n is not None
    has_p = step.top_p is not None
    if not (has_threshold or has_n or has_p):
        raise ValueError("Must specify one of: threshold, top_n, or top_p")
    if has_n and has_p:
        raise ValueError(
            "Can only specify one of top_n or top_p (either may be combined with threshold)"
        )
    if step.combine not in _COMBINE_MODES:
        raise ValueError(f"combine must be one of {_COMBINE_MODES}, got {step.combine!r}")
    if has_n and not _is_tune_marker(step.top_n):
        if isinstance(step.top_n, bool) or not isinstance(step.top_n, (int, np.integer)):
            if not (
                isinstance(step.top_n, (float, np.floating)) and float(step.top_n).is_integer()
            ):
                raise ValueError(f"top_n must be a non-negative integer, got {step.top_n!r}")
        if step.top_n < 0:
            raise ValueError(f"top_n must be >= 0, got {step.top_n}")
    if has_p and not _is_tune_marker(step.top_p) and not (0 < step.top_p <= 1):
        raise ValueError(f"top_p must be in (0, 1], got {step.top_p}")


def _default_score_columns(data: pd.DataFrame, outcome: str) -> List[str]:
    """Default candidate columns: every predictor except the outcome and date/time columns.

    The outcome is never scored. Datetime/timedelta columns cannot be scored by
    any filter and are left untouched by ``bake`` (they are not candidates).
    Categorical predictors stay candidates because ``step_filter_chisq`` /
    ``step_filter_roc_auc`` / mutual-information and RF scoring use them.
    """
    cols = []
    for c in data.columns:
        if c == outcome:
            continue
        dtype = data[c].dtype
        if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(dtype):
            continue
        cols.append(c)
    return cols


def _rank_scores(scores: Dict[str, float]) -> List[tuple]:
    """``(variable, score)`` pairs, best (highest) first; NaN last, ties by name."""

    def key(item):
        var, score = item
        bad = score is None or (isinstance(score, float) and np.isnan(score))
        return (bad, -(score if not bad else 0.0), str(var))

    return sorted(scores.items(), key=key)


def _validate_case_weights_arg(step) -> None:
    cw = getattr(step, "case_weights", None)
    if cw is not None and (not isinstance(cw, str) or not cw):
        raise ValueError(f"case_weights must be a column name (str) or None, got {cw!r}")
    if cw is not None and cw == step.outcome:
        raise ValueError("case_weights cannot be the outcome column")


def _apply_case_weights(step, data: pd.DataFrame, score_cols: List[str]):
    """Resolve the ``case_weights`` column for a supervised filter's scoring path.

    Returns ``(data_used, score_cols, weights)``:

    - the weight column is removed from ``score_cols`` (it is never scored, so
      ``bake`` never drops it -- it passes through untouched);
    - rows with weight ``0`` are removed from ``data_used`` (a zero weight is
      exactly "this row does not exist" for every score);
    - ``weights`` is ``None`` when the remaining positive weights are all equal
      (uniform weights reproduce the unweighted scores exactly), otherwise a
      Series aligned to ``data_used`` normalised to sum to the number of
      positive-weight rows (analytic/importance weights: scaling all weights by
      a constant never changes a score).

    Weights must be numeric, finite and non-negative, with at least one
    positive value.
    """
    cw = getattr(step, "case_weights", None)
    if cw is None:
        return data, score_cols, None
    if cw not in data.columns:
        raise ValueError(f"case_weights column '{cw}' not found in data")
    w = data[cw]
    if not pd.api.types.is_numeric_dtype(w) or pd.api.types.is_bool_dtype(w):
        raise ValueError(f"case_weights column '{cw}' must be numeric")
    w = w.astype(float)
    if not np.all(np.isfinite(w.to_numpy())):
        raise ValueError(f"case_weights column '{cw}' contains missing or infinite values")
    if (w < 0).any():
        raise ValueError(f"case_weights column '{cw}' contains negative weights")
    positive = w > 0
    if not positive.any():
        raise ValueError(f"case_weights column '{cw}' has no positive weights")
    score_cols = [c for c in score_cols if c != cw]
    if len(score_cols) == 0:
        raise ValueError("No columns to score after excluding the case_weights column")
    data_used = data.loc[positive]
    w_pos = w.loc[positive]
    if np.allclose(w_pos.to_numpy(), w_pos.iloc[0], rtol=0.0, atol=0.0):
        return data_used, score_cols, None
    return data_used, score_cols, w_pos * (len(w_pos) / float(w_pos.sum()))


def _weighted_mean_var(v: np.ndarray, w: np.ndarray):
    m = float(np.sum(w * v) / np.sum(w))
    return m, float(np.sum(w * (v - m) ** 2))


def _weighted_f_regression(x: np.ndarray, y: np.ndarray, w: np.ndarray):
    """Weighted single-predictor F test (weighted least squares slope vs 0).

    ``w`` is normalised to sum to ``n``; ``F = r_w^2 / (1 - r_w^2) * (n - 2)``
    with ``r_w`` the weighted Pearson correlation (equals ``f_regression`` for
    equal weights).
    """
    n = len(x)
    mx, sxx = _weighted_mean_var(x, w)
    my, syy = _weighted_mean_var(y, w)
    if n < 3 or sxx <= 0 or syy <= 0:
        return np.nan, np.nan
    sxy = float(np.sum(w * (x - mx) * (y - my)))
    r2 = min(sxy * sxy / (sxx * syy), 1.0)
    if r2 >= 1.0:
        return np.inf, 0.0
    f_stat = r2 / (1.0 - r2) * (n - 2)
    return f_stat, float(stats.f.sf(f_stat, 1, n - 2))


def _weighted_oneway(values: pd.Series, groups: pd.Series, w: pd.Series):
    """Weighted one-way ANOVA F (weights normalised to sum to ``n``)."""
    frame = pd.DataFrame({"v": values.astype(float), "g": groups, "w": w}).dropna()
    n = len(frame)
    levels = frame["g"].unique()
    k = len(levels)
    if k < 2 or n - k <= 0:
        return np.nan, np.nan
    grand = float(np.sum(frame["w"] * frame["v"]) / frame["w"].sum())
    ssb = 0.0
    ssw = 0.0
    for _, part in frame.groupby("g", observed=True):
        wg = part["w"].to_numpy()
        vg = part["v"].to_numpy()
        mg = float(np.sum(wg * vg) / wg.sum())
        ssb += float(wg.sum()) * (mg - grand) ** 2
        ssw += float(np.sum(wg * (vg - mg) ** 2))
    if ssw <= 0:
        return (np.inf, 0.0) if ssb > 0 else (np.nan, np.nan)
    f_stat = (ssb / (k - 1)) / (ssw / (n - k))
    return f_stat, float(stats.f.sf(f_stat, k - 1, n - k))


def _weighted_resample_positions(w: pd.Series, random_state) -> np.ndarray:
    """Systematic resampling of ``len(w)`` row positions with probability proportional to ``w``.

    Used by the k-NN mutual-information score, whose sklearn estimator has no
    ``sample_weight``: a row with weight 2 appears about twice as often as a
    row with weight 1. This is an approximation (duplicated rows are near
    neighbours of each other, which biases k-NN MI upward roughly equally for
    every predictor); it is deterministic for a fixed ``random_state``.
    """
    n = len(w)
    p = w.to_numpy(dtype=float)
    cdf = np.cumsum(p / p.sum())
    cdf[-1] = 1.0
    rng = np.random.default_rng(0 if random_state is None else random_state)
    positions = (rng.uniform() + np.arange(n)) / n
    picks = np.searchsorted(cdf, positions, side="left")
    return np.minimum(picks, n - 1)


class _SupervisedFilterMixin:
    """Shared selection logic and the public ``scores_`` table for supervised filters."""

    def _select_features(self, scores: Dict[str, float]) -> List[str]:
        """Select features by count (top_n / top_p) and/or cutoff (threshold)."""
        for name in ("threshold", "top_n", "top_p"):
            if _is_tune_marker(getattr(self, name)):
                raise ValueError(
                    f"{type(self).__name__}.{name} is still tune(); finalize it "
                    "(tune_grid/tune_random + finalize_workflow) before prep()."
                )
        if len(scores) == 0:
            return []
        ranked = _rank_scores(scores)
        ordered = [var for var, _ in ranked]

        count_set = None
        if self.top_n is not None:
            count_set = set(ordered[: int(self.top_n)])
        elif self.top_p is not None:
            n_keep = max(1, int(len(ordered) * self.top_p))
            count_set = set(ordered[:n_keep])

        cutoff_set = None
        if self.threshold is not None:
            cutoff_set = {
                var
                for var, score in ranked
                if score is not None and not np.isnan(score) and score >= self.threshold
            }

        if count_set is None:
            keep = cutoff_set
        elif cutoff_set is None:
            keep = count_set
        elif self.combine == "or":
            keep = count_set | cutoff_set
        else:
            keep = count_set & cutoff_set
        return [var for var in ordered if var in keep]

    @property
    def scores_(self) -> pd.DataFrame:
        """Tidy score table of the prepared step.

        Columns ``variable``, ``score``, ``rank`` (1 = best) and ``selected``,
        one row per scored candidate, best first. Higher scores are better for
        every filter (``-log10(p)`` for the p-value based tests). Returns a copy.
        """
        if not getattr(self, "_is_prepared", False):
            raise ValueError("scores_ is only available after prep()")
        ranked = _rank_scores(self._scores)
        selected = set(self._selected_features)
        return pd.DataFrame(
            {
                "variable": [var for var, _ in ranked],
                "score": [float(score) for _, score in ranked],
                "rank": list(range(1, len(ranked) + 1)),
                "selected": [var in selected for var, _ in ranked],
            }
        )


@dataclass
class StepFilterAnova(_SupervisedFilterMixin):
    """
    Filter features using ANOVA F-test.

    Tests if groups (for categorical outcome) have different means, or if
    categorical predictors have different distributions (for numeric outcome).

    Parameters
    ----------
    outcome : str
        Name of the outcome variable
    threshold : float, optional
        Minimum score to keep feature. If None, uses top_n or top_p
    top_n : int, optional
        Keep top N features by score
    top_p : float, optional
        Keep top proportion of features (e.g., 0.2 for top 20%)
    use_pvalue : bool, default=True
        If True, use -log10(p-value) as score. If False, use F-statistic
    columns : selector, optional
        Which columns to score. If None, uses all numeric columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step
    case_weights : str, optional
        Name of a non-negative numeric case-weight column. The column is never
        scored and is passed through ``bake`` untouched. Zero-weight rows are
        ignored when scoring; equal weights reproduce the unweighted scores.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_filter_anova
    >>>
    >>> # Keep top 20% of features by ANOVA F-test
    >>> rec = recipe(data, "species ~ .").step_filter_anova(
    ...     outcome='species', top_p=0.2
    ... )
    >>>
    >>> # Keep features with p-value < 0.05 (score > 1.3)
    >>> rec = recipe(data, "price ~ .").step_filter_anova(
    ...     outcome='price', threshold=1.3, use_pvalue=True
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    use_pvalue: bool = True
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    combine: str = "and"
    case_weights: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        # Validate selection mode
        _validate_selection_args(self)
        _validate_case_weights_arg(self)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by computing scores and selecting features."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to score
        if self.columns is None:
            # Use all columns except outcome
            score_cols = _default_score_columns(data, self.outcome)
        elif isinstance(self.columns, str):
            score_cols = [self.columns]
        elif callable(self.columns):
            score_cols = self.columns(data)
        else:
            score_cols = list(self.columns)

        # Remove outcome if accidentally included
        score_cols = [c for c in score_cols if c != self.outcome]

        if len(score_cols) == 0:
            raise ValueError("No columns to score after resolving selector")

        # Compute scores and create a new prepared instance (not mutate self)
        data_w, score_cols, weights = _apply_case_weights(self, data, score_cols)
        prepared = replace(self)
        prepared._scores = self._compute_anova_scores(
            data_w[score_cols], data_w[self.outcome], weights=weights
        )

        # Select features based on threshold/top_n/top_p
        prepared._selected_features = self._select_features(prepared._scores)

        prepared._is_prepared = True
        return prepared

    def _compute_anova_scores(
        self, X: pd.DataFrame, y: pd.Series, weights: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Compute ANOVA / F-regression scores for each feature.

        For numeric predictor + numeric outcome pairs the implementation uses a
        single vectorised ``sklearn.feature_selection.f_regression`` call which
        is 20-100x faster than fitting individual ``LinearRegression`` models.
        Categorical predictor/outcome combinations still fall back to
        ``scipy.stats.f_oneway`` per column.
        """
        from sklearn.feature_selection import f_regression

        if weights is not None:
            return self._compute_anova_scores_weighted(X, y, weights)

        scores = {}
        y_is_categorical = _is_discrete(y)

        # --- Separate numeric and categorical predictor columns ---
        numeric_cols = [c for c in X.columns if not (_is_discrete(X[c]))]
        categorical_cols = [c for c in X.columns if c not in numeric_cols]

        # ------------------------------------------------------------------
        # Vectorised path: numeric predictors + numeric outcome
        # ------------------------------------------------------------------
        numeric_cols_done: List[str] = []
        if not y_is_categorical and numeric_cols:
            X_num = X[numeric_cols]
            mask = ~(X_num.isna().any(axis=1) | y.isna())
            X_clean = X_num[mask].values
            y_clean = y[mask].values

            if X_clean.shape[0] >= 3 and X_clean.shape[1] >= 1:
                try:
                    f_stats, p_vals = f_regression(X_clean, y_clean)
                    for col, f_stat, p_val in zip(numeric_cols, f_stats, p_vals):
                        if self.use_pvalue:
                            if np.isnan(p_val):
                                scores[col] = (
                                    0.0  # undefined test (e.g. constant column): no evidence
                                )
                            elif p_val == 0:
                                scores[col] = np.inf
                            else:
                                scores[col] = -np.log10(p_val)
                        else:
                            scores[col] = float(f_stat) if not np.isnan(f_stat) else 0.0
                    numeric_cols_done = numeric_cols
                except Exception as e:
                    warnings.warn(f"Vectorised f_regression failed, falling back per-column: {e}")
            else:
                # Not enough data — assign 0 to all numeric cols
                for col in numeric_cols:
                    scores[col] = 0.0
                numeric_cols_done = numeric_cols

        # ------------------------------------------------------------------
        # Per-column path: remaining numeric (fallback) + categorical cases
        # ------------------------------------------------------------------
        remaining_cols = [c for c in X.columns if c not in numeric_cols_done]

        for col in remaining_cols:
            try:
                x = X[col]
                x_is_categorical = _is_discrete(x)

                if y_is_categorical and not x_is_categorical:
                    # Numeric predictor -> Categorical outcome: standard ANOVA
                    groups = [x[y == level].dropna() for level in y.unique()]
                    groups = [g for g in groups if len(g) > 0]
                    if len(groups) < 2:
                        scores[col] = 0.0
                        continue
                    f_stat, p_val = stats.f_oneway(*groups)

                elif not y_is_categorical and x_is_categorical:
                    # Categorical predictor -> Numeric outcome
                    groups = [y[x == level].dropna() for level in x.unique()]
                    groups = [g for g in groups if len(g) > 0]
                    if len(groups) < 2:
                        scores[col] = 0.0
                        continue
                    f_stat, p_val = stats.f_oneway(*groups)

                elif not y_is_categorical and not x_is_categorical:
                    # Numeric + numeric fallback (used when vectorised path failed)
                    mask = ~(x.isna() | y.isna())
                    x_clean_col = x[mask].values.reshape(-1, 1)
                    y_clean_col = y[mask].values
                    if len(x_clean_col) < 3:
                        scores[col] = 0.0
                        continue
                    f_arr, p_arr = f_regression(x_clean_col, y_clean_col)
                    f_stat, p_val = float(f_arr[0]), float(p_arr[0])

                else:
                    # Both categorical: chi-squared is more appropriate — score 0
                    scores[col] = 0.0
                    continue

                if self.use_pvalue:
                    if np.isnan(p_val):
                        scores[col] = 0.0  # undefined test (e.g. constant column): no evidence
                    elif p_val == 0:
                        scores[col] = np.inf
                    else:
                        scores[col] = -np.log10(p_val)
                else:
                    scores[col] = float(f_stat) if not np.isnan(f_stat) else 0.0

            except Exception as e:
                warnings.warn(f"ANOVA test failed for feature '{col}': {e}")
                scores[col] = 0.0  # failed test: no evidence (p = 1)

        return scores

    def _anova_score_value(self, f_stat: float, p_val: float) -> float:
        if self.use_pvalue:
            if np.isnan(p_val):
                return 0.0
            if p_val == 0:
                return np.inf
            return float(-np.log10(p_val))
        return float(f_stat) if not np.isnan(f_stat) else 0.0

    def _compute_anova_scores_weighted(
        self, X: pd.DataFrame, y: pd.Series, weights: pd.Series
    ) -> Dict[str, float]:
        """Case-weighted ANOVA / F-regression scores.

        Numeric x numeric: weighted-least-squares F (``_weighted_f_regression``).
        Numeric vs categorical: weighted one-way ANOVA (``_weighted_oneway``).
        Weights are renormalised to sum to the number of complete rows per
        column, so the degrees of freedom are the usual ``n - 2`` / ``n - k``.
        """
        scores: Dict[str, float] = {}
        y_is_categorical = _is_discrete(y)
        for col in X.columns:
            x = X[col]
            x_is_categorical = _is_discrete(x)
            mask = ~(x.isna() | y.isna())
            if mask.sum() < 3:
                scores[col] = 0.0
                continue
            w = weights[mask].to_numpy(dtype=float)
            w = w * (len(w) / w.sum())
            w_series = pd.Series(w, index=x[mask].index)
            try:
                if y_is_categorical and not x_is_categorical:
                    f_stat, p_val = _weighted_oneway(x[mask], y[mask], w_series)
                elif not y_is_categorical and x_is_categorical:
                    f_stat, p_val = _weighted_oneway(y[mask], x[mask], w_series)
                elif not y_is_categorical and not x_is_categorical:
                    f_stat, p_val = _weighted_f_regression(
                        x[mask].to_numpy(dtype=float), y[mask].to_numpy(dtype=float), w
                    )
                else:
                    scores[col] = 0.0
                    continue
            except Exception as e:
                warnings.warn(f"Weighted ANOVA test failed for feature '{col}': {e}")
                scores[col] = 0.0
                continue
            scores[col] = self._anova_score_value(f_stat, p_val)
        return scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply the filter to new data."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        # Drop only candidate columns that were not selected
        # (preserves date, group, and other non-predictor columns)
        candidates = (
            set(self._scores.keys()) if hasattr(self, "_scores") and self._scores else set()
        )
        cols_to_drop = [
            c for c in data.columns if c in candidates and c not in self._selected_features
        ]
        return data.drop(columns=cols_to_drop)


@dataclass
class StepFilterRfImportance(_SupervisedFilterMixin):
    """
    Filter features using Random Forest feature importance.

    Ranks features by the Random Forest's impurity-based importance
    (``feature_importances_``, mean decrease in impurity) on the training data.
    This is NOT permutation importance; impurity importance can favour
    high-cardinality / continuous features. For permutation importance use
    ``step_select_permutation``.
    Works with both classification and regression outcomes, and handles non-linear
    relationships and feature interactions.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable
    threshold : float, optional
        Minimum importance score to keep feature
    top_n : int, optional
        Keep top N features by importance
    top_p : float, optional
        Keep top proportion of features
    trees : int, default=100
        Number of trees in random forest
    mtry : int, optional
        Number of features to sample per split. If None, uses sqrt(n_features)
    min_n : int, default=2
        Minimum samples per leaf
    random_state : int, optional
        Random seed for reproducibility
    columns : selector, optional
        Which columns to score
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier
    case_weights : str, optional
        Name of a non-negative numeric case-weight column (never scored, passed
        through ``bake`` untouched; zero-weight rows are ignored when scoring).

    Examples
    --------
    >>> # Keep top 10 features by RF importance
    >>> rec = recipe(data, "y ~ .").step_filter_rf_importance(
    ...     outcome='y', top_n=10, trees=200
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    trees: int = 100
    mtry: Optional[int] = None
    min_n: int = 2
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    combine: str = "and"
    case_weights: Optional[str] = None

    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        _validate_selection_args(self)
        _validate_case_weights_arg(self)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare step by computing RF importance scores."""
        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
        if self.columns is None:
            score_cols = _default_score_columns(data, self.outcome)
        elif isinstance(self.columns, str):
            score_cols = [self.columns]
        elif callable(self.columns):
            score_cols = self.columns(data)
        else:
            score_cols = list(self.columns)

        # Exclude outcome and datetime columns
        score_cols = [
            c
            for c in score_cols
            if c != self.outcome and not pd.api.types.is_datetime64_any_dtype(data[c])
        ]

        if len(score_cols) == 0:
            raise ValueError("No columns to score")

        # Compute RF importance scores and create a new prepared instance
        data_w, score_cols, weights = _apply_case_weights(self, data, score_cols)
        prepared = replace(self)
        prepared._scores = self._compute_rf_importance(
            data_w[score_cols], data_w[self.outcome], weights=weights
        )
        prepared._selected_features = self._select_features(prepared._scores)
        prepared._is_prepared = True
        return prepared

    def _compute_rf_importance(
        self, X: pd.DataFrame, y: pd.Series, weights: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Compute Random Forest feature importance."""
        # Identify numeric and categorical columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # Remove zero-variance numeric columns
        non_zv_cols = []
        if len(numeric_cols) > 0:
            variances = X[numeric_cols].var()
            non_zv_numeric = variances[variances > 0].index.tolist()
            non_zv_cols.extend(non_zv_numeric)

        # Keep all categorical columns (variance check doesn't apply)
        non_zv_cols.extend(cat_cols)

        if len(non_zv_cols) == 0:
            return {col: 0.0 for col in X.columns}

        X_clean = X[non_zv_cols].copy()

        # Handle categorical columns (one-hot encode). Build an explicit
        # feature-name -> original-column map from the actual dummy columns
        # pandas produces for each categorical column, rather than inferring
        # it later via str.startswith() -- prefix matching against ALL
        # feature names (numeric columns included) wrongly attributes a
        # longer column's score to any shorter column whose name is a
        # literal string prefix of it (e.g. 'x1' absorbing 'x10').
        cat_cols_clean = X_clean.select_dtypes(include=["object", "category"]).columns
        feature_to_orig = {col: col for col in X_clean.columns if col not in cat_cols_clean}
        if len(cat_cols_clean) > 0:
            for cat_col in cat_cols_clean:
                dummy_names = pd.get_dummies(
                    X_clean[cat_col], prefix=cat_col, drop_first=True
                ).columns
                feature_to_orig.update({name: cat_col for name in dummy_names})
            X_clean = pd.get_dummies(X_clean, columns=cat_cols_clean, drop_first=True)

        # Drop rows with missing values
        mask = ~(X_clean.isna().any(axis=1) | y.isna())
        X_clean = X_clean[mask]
        y_clean = y[mask]

        if len(X_clean) < 10:
            return {col: 0.0 for col in X.columns}

        # Determine task type
        y_is_categorical = _is_discrete(y_clean)

        # Set mtry
        mtry = self.mtry if self.mtry is not None else max(1, int(np.sqrt(X_clean.shape[1])))
        mtry = min(mtry, X_clean.shape[1])

        # Fit Random Forest
        if y_is_categorical:
            rf = RandomForestClassifier(
                n_estimators=self.trees,
                max_features=mtry,
                min_samples_leaf=self.min_n,
                random_state=self.random_state,
                n_jobs=-1,
            )
        else:
            rf = RandomForestRegressor(
                n_estimators=self.trees,
                max_features=mtry,
                min_samples_leaf=self.min_n,
                random_state=self.random_state,
                n_jobs=-1,
            )

        if weights is not None:
            rf.fit(X_clean, y_clean, sample_weight=weights.loc[X_clean.index].to_numpy(dtype=float))
        else:
            rf.fit(X_clean, y_clean)

        # Extract feature importances
        importances = rf.feature_importances_

        # Map back to original column names
        scores = {}
        feature_names = X_clean.columns.tolist()

        for orig_col in X.columns:
            if orig_col in non_zv_cols:
                # Find matching features (handles one-hot encoded) via the explicit map
                matching_indices = [
                    i
                    for i, name in enumerate(feature_names)
                    if feature_to_orig.get(name) == orig_col
                ]
                if matching_indices:
                    # Sum importance across one-hot encoded features
                    scores[orig_col] = sum(importances[i] for i in matching_indices)
                else:
                    scores[orig_col] = 0.0
            else:
                scores[orig_col] = 0.0

        return scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply filter to new data."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        # Drop only candidate columns that were not selected
        # (preserves date, group, and other non-predictor columns)
        candidates = (
            set(self._scores.keys()) if hasattr(self, "_scores") and self._scores else set()
        )
        cols_to_drop = [
            c for c in data.columns if c in candidates and c not in self._selected_features
        ]
        return data.drop(columns=cols_to_drop)


@dataclass
class StepFilterMutualInfo(_SupervisedFilterMixin):
    """
    Filter features using mutual information (information gain).

    Measures the mutual dependence between features and outcome using entropy.
    Works for both classification and regression, capturing non-linear relationships.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    threshold : float, optional
        Minimum MI score to keep feature
    top_n : int, optional
        Keep top N features
    top_p : float, optional
        Keep top proportion
    n_neighbors : int, default=3
        Number of neighbors for MI estimation
    random_state : int, optional
        Random seed
    columns : selector, optional
        Which columns to score
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier
    case_weights : str, optional
        Name of a non-negative numeric case-weight column (never scored, passed
        through ``bake`` untouched; zero-weight rows are ignored when scoring).

    Examples
    --------
    >>> # Keep features with MI > 0.1
    >>> rec = recipe(data, "y ~ .").step_filter_mutual_info(
    ...     outcome='y', threshold=0.1
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    n_neighbors: int = 3
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    combine: str = "and"
    case_weights: Optional[str] = None

    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        _validate_selection_args(self)
        _validate_case_weights_arg(self)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare step by computing mutual information scores."""
        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
        if self.columns is None:
            score_cols = _default_score_columns(data, self.outcome)
        elif isinstance(self.columns, str):
            score_cols = [self.columns]
        elif callable(self.columns):
            score_cols = self.columns(data)
        else:
            score_cols = list(self.columns)

        # Exclude outcome and datetime columns
        score_cols = [
            c
            for c in score_cols
            if c != self.outcome and not pd.api.types.is_datetime64_any_dtype(data[c])
        ]

        if len(score_cols) == 0:
            raise ValueError("No columns to score")

        # Compute MI scores and create a new prepared instance
        data_w, score_cols, weights = _apply_case_weights(self, data, score_cols)
        prepared = replace(self)
        prepared._scores = self._compute_mutual_info(
            data_w[score_cols], data_w[self.outcome], weights=weights
        )
        prepared._selected_features = self._select_features(prepared._scores)
        prepared._is_prepared = True
        return prepared

    def _compute_mutual_info(
        self, X: pd.DataFrame, y: pd.Series, weights: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Compute mutual information scores."""
        # Handle categorical columns. Build an explicit feature-name ->
        # original-column map from the actual dummy columns pandas produces
        # for each categorical column, rather than inferring it later via
        # str.startswith() -- prefix matching against ALL feature names
        # (numeric columns included) wrongly attributes a longer column's
        # score to any shorter column whose name is a literal string prefix
        # of it (e.g. 'x1' absorbing 'x10').
        X_clean = X.copy()
        cat_cols = X_clean.select_dtypes(include=["object", "category"]).columns
        feature_to_orig = {col: col for col in X_clean.columns if col not in cat_cols}
        if len(cat_cols) > 0:
            for cat_col in cat_cols:
                dummy_names = pd.get_dummies(
                    X_clean[cat_col], prefix=cat_col, drop_first=True
                ).columns
                feature_to_orig.update({name: cat_col for name in dummy_names})
            X_clean = pd.get_dummies(X_clean, columns=cat_cols, drop_first=True)

        # Drop rows with missing
        mask = ~(X_clean.isna().any(axis=1) | y.isna())
        X_clean = X_clean[mask]
        y_clean = y[mask]

        if len(X_clean) < 5:
            return {col: 0.0 for col in X.columns}

        if weights is not None:
            # sklearn's k-NN MI has no sample_weight: approximate case weights by
            # systematic weighted resampling (see _weighted_resample_positions).
            pos = _weighted_resample_positions(weights.loc[X_clean.index], self.random_state)
            X_clean = X_clean.iloc[pos].reset_index(drop=True)
            y_clean = y_clean.iloc[pos].reset_index(drop=True)

        # Determine task type
        y_is_categorical = _is_discrete(y_clean)

        # Compute MI
        if y_is_categorical:
            mi_scores = mutual_info_classif(
                X_clean, y_clean, n_neighbors=self.n_neighbors, random_state=self.random_state
            )
        else:
            mi_scores = mutual_info_regression(
                X_clean, y_clean, n_neighbors=self.n_neighbors, random_state=self.random_state
            )

        # Map back to original columns
        scores = {}
        feature_names = X_clean.columns.tolist()

        for orig_col in X.columns:
            matching_indices = [
                i for i, name in enumerate(feature_names) if feature_to_orig.get(name) == orig_col
            ]
            if matching_indices:
                scores[orig_col] = sum(mi_scores[i] for i in matching_indices)
            else:
                scores[orig_col] = 0.0

        return scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply filter to new data."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        # Drop only candidate columns that were not selected
        # (preserves date, group, and other non-predictor columns)
        candidates = (
            set(self._scores.keys()) if hasattr(self, "_scores") and self._scores else set()
        )
        cols_to_drop = [
            c for c in data.columns if c in candidates and c not in self._selected_features
        ]
        return data.drop(columns=cols_to_drop)


@dataclass
class StepFilterRocAuc(_SupervisedFilterMixin):
    """
    Filter features using ROC AUC scores.

    Computes area under ROC curve for each feature individually against the outcome.
    Works for binary and multiclass classification. For regression, swaps roles to
    treat numeric outcome as predictor.

    Parameters
    ----------
    outcome : str
        Name of outcome variable (must be categorical)
    threshold : float, optional
        Minimum AUC to keep feature (range: 0.5-1.0)
    top_n : int, optional
        Keep top N features
    top_p : float, optional
        Keep top proportion
    multiclass_strategy : str, default='ovr'
        For multiclass: 'ovr' (one-vs-rest) or 'ovo' (one-vs-one)
    columns : selector, optional
        Which columns to score
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier
    case_weights : str, optional
        Name of a non-negative numeric case-weight column (never scored, passed
        through ``bake`` untouched; zero-weight rows are ignored when scoring).

    Examples
    --------
    >>> # Keep features with AUC > 0.7
    >>> rec = recipe(data, "species ~ .").step_filter_roc_auc(
    ...     outcome='species', threshold=0.7
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    multiclass_strategy: str = "ovr"
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    combine: str = "and"
    case_weights: Optional[str] = None

    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        _validate_selection_args(self)
        _validate_case_weights_arg(self)

        if self.multiclass_strategy not in ["ovr", "ovo"]:
            raise ValueError(
                f"multiclass_strategy must be 'ovr' or 'ovo', got {self.multiclass_strategy}"
            )
        if self.case_weights is not None and self.multiclass_strategy == "ovo":
            raise ValueError(
                "case_weights are not supported with multiclass_strategy='ovo' "
                "(sklearn's one-vs-one ROC AUC has no sample_weight); use 'ovr'"
            )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare step by computing ROC AUC scores."""
        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
        if self.columns is None:
            score_cols = _default_score_columns(data, self.outcome)
        elif isinstance(self.columns, str):
            score_cols = [self.columns]
        elif callable(self.columns):
            score_cols = self.columns(data)
        else:
            score_cols = list(self.columns)

        # Exclude outcome and datetime columns
        score_cols = [
            c
            for c in score_cols
            if c != self.outcome and not pd.api.types.is_datetime64_any_dtype(data[c])
        ]

        if len(score_cols) == 0:
            raise ValueError("No columns to score")

        # Compute ROC AUC scores and create a new prepared instance
        data_w, score_cols, weights = _apply_case_weights(self, data, score_cols)
        prepared = replace(self)
        prepared._scores = self._compute_roc_auc(
            data_w[score_cols], data_w[self.outcome], weights=weights
        )
        prepared._selected_features = self._select_features(prepared._scores)
        prepared._is_prepared = True
        return prepared

    def _compute_roc_auc(
        self, X: pd.DataFrame, y: pd.Series, weights: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Compute ROC AUC scores for each feature."""
        scores = {}

        # Check if outcome is categorical
        y_is_categorical = _is_discrete(y)

        if not y_is_categorical:
            # Outcome is numeric - swap roles (treat y as predictor for each X)
            for col in X.columns:
                x = X[col]
                x_is_categorical = _is_discrete(x)

                if not x_is_categorical:
                    scores[col] = 0.5  # Both numeric - ROC AUC not applicable
                    continue

                # Categorical X, numeric Y - compute AUC
                mask = ~(x.isna() | y.isna())
                x_clean = x[mask]
                y_clean = y[mask]

                if len(x_clean.unique()) < 2:
                    scores[col] = 0.5
                    continue

                try:
                    auc = roc_auc_score(
                        x_clean,
                        y_clean,
                        multi_class=self.multiclass_strategy,
                        sample_weight=None if weights is None else weights[mask].to_numpy(),
                    )
                    # Transform: max(auc, 1-auc) to account for reverse direction
                    scores[col] = max(auc, 1 - auc)
                except Exception as e:
                    warnings.warn(f"ROC AUC computation failed for feature '{col}': {e}")
                    scores[col] = 0.5
        else:
            # Outcome is categorical - standard ROC AUC
            for col in X.columns:
                x = X[col]

                # Drop missing
                mask = ~(x.isna() | y.isna())
                x_clean = x[mask]
                y_clean = y[mask]

                if len(x_clean) < 10:
                    scores[col] = 0.5
                    continue
                sw = None if weights is None else weights[mask].to_numpy()

                try:
                    # For categorical X, use one-hot encoding
                    x_is_categorical = _is_discrete(x_clean)
                    if x_is_categorical:
                        # Create binary indicators and average their AUCs
                        aucs = []
                        for level in x_clean.unique():
                            x_binary = (x_clean == level).astype(int)
                            try:
                                auc = roc_auc_score(
                                    y_clean,
                                    x_binary,
                                    multi_class=self.multiclass_strategy,
                                    sample_weight=sw,
                                )
                                aucs.append(max(auc, 1 - auc))
                            except (ValueError, TypeError):
                                pass
                        scores[col] = np.mean(aucs) if aucs else 0.5
                    else:
                        # Numeric predictor
                        auc = roc_auc_score(
                            y_clean,
                            x_clean,
                            multi_class=self.multiclass_strategy,
                            sample_weight=sw,
                        )
                        scores[col] = max(auc, 1 - auc)
                except Exception as e:
                    warnings.warn(f"ROC AUC computation failed for feature '{col}': {e}")
                    scores[col] = 0.5

        return scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply filter to new data."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        # Drop only candidate columns that were not selected
        # (preserves date, group, and other non-predictor columns)
        candidates = (
            set(self._scores.keys()) if hasattr(self, "_scores") and self._scores else set()
        )
        cols_to_drop = [
            c for c in data.columns if c in candidates and c not in self._selected_features
        ]
        return data.drop(columns=cols_to_drop)


_FISHER_RXC_RESAMPLES = 9999


@dataclass
class StepFilterChisq(_SupervisedFilterMixin):
    """
    Filter features using Chi-squared or Fisher exact test.

    Tests independence between categorical variables using contingency tables.
    Works for categorical predictors and categorical outcomes.

    Parameters
    ----------
    outcome : str
        Name of outcome variable (must be categorical)
    threshold : float, optional
        Minimum score (-log10 p-value) to keep feature
    top_n : int, optional
        Keep top N features
    top_p : float, optional
        Keep top proportion
    method : str, default='chisq'
        Test method: 'chisq' (chi-squared) or 'fisher' (Fisher exact).
        For 2x2 tables Fisher is scipy's exact test (statistic ``-log(odds ratio)``).
        For r x c tables it is the Fisher-Freeman-Halton test, evaluated as a
        seeded Monte-Carlo permutation p-value (9999 resamples; standard error
        about 0.005 near p = 0.5) because scipy offers no exact r x c
        enumeration; the statistic is then the chi-squared value.
    use_pvalue : bool, default=True
        If True, use -log10(p-value). If False, use test statistic
    columns : selector, optional
        Which columns to score
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier
    case_weights : str, optional
        Name of a non-negative numeric case-weight column (never scored, passed
        through ``bake`` untouched; zero-weight rows are ignored when scoring).
    random_state : int, default=0
        Seed for the r x c Fisher Monte-Carlo p-value (unused otherwise).

    Examples
    --------
    >>> # Keep categorical features with p < 0.05
    >>> rec = recipe(data, "species ~ .").step_filter_chisq(
    ...     outcome='species', threshold=1.3  # -log10(0.05) ≈ 1.3
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    method: str = "chisq"
    use_pvalue: bool = True
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    combine: str = "and"
    case_weights: Optional[str] = None
    random_state: int = 0

    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        _validate_selection_args(self)
        _validate_case_weights_arg(self)

        if self.method not in ["chisq", "fisher"]:
            raise ValueError(f"method must be 'chisq' or 'fisher', got {self.method}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare step by computing chi-squared/Fisher test scores."""
        if self.skip or not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
        if self.columns is None:
            score_cols = _default_score_columns(data, self.outcome)
        elif isinstance(self.columns, str):
            score_cols = [self.columns]
        elif callable(self.columns):
            score_cols = self.columns(data)
        else:
            score_cols = list(self.columns)

        # Exclude outcome and datetime columns
        score_cols = [
            c
            for c in score_cols
            if c != self.outcome and not pd.api.types.is_datetime64_any_dtype(data[c])
        ]

        if len(score_cols) == 0:
            raise ValueError("No columns to score")

        # Compute chi-squared scores and create a new prepared instance
        data_w, score_cols, weights = _apply_case_weights(self, data, score_cols)
        prepared = replace(self)
        prepared._scores = self._compute_chisq_scores(
            data_w[score_cols], data_w[self.outcome], weights=weights
        )
        prepared._selected_features = self._select_features(prepared._scores)
        prepared._is_prepared = True
        return prepared

    def _compute_chisq_scores(
        self, X: pd.DataFrame, y: pd.Series, weights: Optional[pd.Series] = None
    ) -> Dict[str, float]:
        """Compute chi-squared or Fisher exact test scores."""
        scores = {}

        for col in X.columns:
            x = X[col]

            # Both must be categorical
            x_is_cat = _is_discrete(x)
            y_is_cat = _is_discrete(y)

            if not (x_is_cat and y_is_cat):
                scores[col] = 0.0  # not applicable: no evidence (p = 1)
                continue

            # Create contingency table
            try:
                mask = ~(x.isna() | y.isna())
                x_clean = x[mask]
                y_clean = y[mask]

                if len(x_clean) < 5:
                    scores[col] = 0.0  # too few rows: no evidence (p = 1)
                    continue

                if weights is None:
                    contingency = pd.crosstab(x_clean, y_clean)
                else:
                    # Weighted cell counts (weights normalised to sum to n).
                    w_clean = weights[mask].astype(float)
                    w_clean = w_clean * (len(w_clean) / w_clean.sum())
                    contingency = pd.crosstab(
                        x_clean, y_clean, values=w_clean, aggfunc="sum"
                    ).fillna(0.0)

                if self.method == "chisq":
                    chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
                    stat = chi2
                else:  # fisher
                    table = contingency if weights is None else np.rint(contingency).astype(int)
                    if contingency.shape == (2, 2):
                        oddsratio, p_val = stats.fisher_exact(table)
                        stat = -np.log(oddsratio) if oddsratio > 0 else 0.0
                    else:
                        # r x c: scipy's Fisher-Freeman-Halton test is a seeded Monte-Carlo
                        # permutation p-value (9999 resamples); the statistic is the
                        # chi-squared value, as an r x c table has no single odds ratio.
                        try:
                            p_val = stats.fisher_exact(
                                np.asarray(table),
                                method=stats.PermutationMethod(
                                    n_resamples=_FISHER_RXC_RESAMPLES,
                                    rng=np.random.default_rng(self.random_state),
                                ),
                            ).pvalue
                        except (AttributeError, TypeError, ValueError):
                            # Older scipy (the pin allows >=1.8) has no r x c Fisher test.
                            warnings.warn(
                                f"method='fisher' on the {contingency.shape[0]}x"
                                f"{contingency.shape[1]} table for feature '{col}' needs a "
                                "scipy with r x c fisher_exact; this scipy lacks it, so the "
                                "score uses the chi-squared test instead.",
                                UserWarning,
                                stacklevel=2,
                            )
                            p_val = stats.chi2_contingency(contingency)[1]
                        stat = stats.chi2_contingency(contingency)[0]

                if self.use_pvalue:
                    if np.isnan(p_val):
                        scores[col] = 0.0  # undefined test (e.g. constant column): no evidence
                    elif p_val == 0:
                        scores[col] = np.inf
                    else:
                        scores[col] = -np.log10(p_val)
                else:
                    scores[col] = stat if not np.isnan(stat) else 0.0

            except Exception as e:
                warnings.warn(f"Chi-squared test failed for feature '{col}': {e}")
                scores[col] = 0.0

        return scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply filter to new data."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        # Drop only candidate columns that were not selected
        # (preserves date, group, and other non-predictor columns)
        candidates = (
            set(self._scores.keys()) if hasattr(self, "_scores") and self._scores else set()
        )
        cols_to_drop = [
            c for c in data.columns if c in candidates and c not in self._selected_features
        ]
        return data.drop(columns=cols_to_drop)


@dataclass
class StepSelectShap(_SupervisedFilterMixin):
    """
    Select features using SHAP (SHapley Additive exPlanations) values.

    Uses SHAP values to explain feature importance and selects the most important
    features. Supports both tree-based models (TreeExplainer) and other models
    (KernelExplainer).

    IMPORTANT: By default, uses time series cross-validation (cv_type='timeseries')
    to prevent temporal data leakage. The model is trained on each CV fold's training
    data and SHAP values are computed on the test data, then averaged across folds
    for robust importance estimates.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable
    model : sklearn-compatible model
        Model specification to use. Will be cloned and fitted on each CV fold.
        Must have fit() and predict() methods.
    threshold : float, optional
        Minimum SHAP value to keep feature. If None, uses top_n or top_p
    top_n : int, optional
        Keep top N features by SHAP value
    top_p : float, optional
        Keep top proportion of features (e.g., 0.2 for top 20%)
    cv_folds : int, default=5
        Number of cross-validation folds for SHAP importance estimation
    cv_type : str, default='timeseries'
        Type of cross-validation:
        - 'timeseries': TimeSeriesSplit (default, prevents temporal leakage)
        - 'blocked': BlockedTimeSeriesSplit with gap between train/test
        - 'kfold': Standard KFold (use only for non-time-series data)
    cv_gap : int, default=0
        Gap between train and test sets for 'blocked' cv_type
    shap_samples : int, optional
        Number of samples to use for KernelExplainer (speeds up computation).
        Only used for non-tree models. Default: None (use all samples)
    random_state : int, optional
        Random seed for sampling
    columns : selector, optional
        Which columns to score. If None, uses all except outcome
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> model = RandomForestRegressor(n_estimators=50, random_state=42)
    >>>
    >>> # Default: uses time series CV to prevent data leakage
    >>> rec = recipe(data, "y ~ .").step_select_shap(
    ...     outcome='y', model=model, top_n=10
    ... )
    >>>
    >>> # Use blocked CV with gap
    >>> rec = recipe(data, "y ~ .").step_select_shap(
    ...     outcome='y', model=model, top_n=10,
    ...     cv_type='blocked', cv_gap=5
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    model: Any
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    cv_folds: int = 5
    cv_type: str = "timeseries"
    cv_gap: int = 0
    # Time-series CV windowing (time_series_cv-style). When cv_initial/cv_assess/
    # cv_slice_limit or a non-zero cv_skip is set on a temporal cv_type, the
    # internal CV uses an expanding/rolling window over rows instead of a plain
    # TimeSeriesSplit. cv_window: 'expanding' (cumulative) or 'rolling'.
    cv_initial: Optional[int] = None
    cv_assess: Optional[int] = None
    cv_skip: int = 0
    cv_slice_limit: Optional[int] = None
    cv_window: str = "expanding"
    shap_samples: Optional[int] = None
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    combine: str = "and"

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        # Validate selection mode
        _validate_selection_args(self)

        if self.model is None:
            raise ValueError("model parameter is required for SHAP-based selection")

        if self.cv_folds < 1:
            raise ValueError(f"cv_folds must be >= 1, got {self.cv_folds}")

        if self.cv_type not in ("timeseries", "blocked", "kfold"):
            raise ValueError(
                f"cv_type must be 'timeseries', 'blocked', or 'kfold', got '{self.cv_type}'"
            )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by computing SHAP values and selecting features."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to score
        if self.columns is None:
            score_cols = _default_score_columns(data, self.outcome)
        elif isinstance(self.columns, str):
            score_cols = [self.columns]
        elif isinstance(self.columns, list):
            score_cols = self.columns
        elif callable(self.columns):
            score_cols = self.columns(data)
        else:
            raise TypeError(f"columns must be str, list, callable, or None")

        # Exclude outcome and datetime columns
        score_cols = [
            c
            for c in score_cols
            if c != self.outcome and not pd.api.types.is_datetime64_any_dtype(data[c])
        ]

        if len(score_cols) == 0:
            raise ValueError("No columns to score after excluding datetime columns")

        X = data[score_cols]

        # Auto-encode categorical/string columns for internal model fitting
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols:
            import warnings

            warnings.warn(
                f"step_select_shap: auto-encoding {len(cat_cols)} categorical column(s) "
                f"({cat_cols}) via one-hot encoding for internal model fitting.",
                UserWarning,
                stacklevel=2,
            )
            X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
            # Build mapping from encoded columns back to original columns
            encoded_to_original = {}
            for col in X_encoded.columns:
                if col in X.columns:
                    encoded_to_original[col] = col
                else:
                    # Find which original cat col this dummy came from
                    for cat_col in cat_cols:
                        if col.startswith(cat_col + "_"):
                            encoded_to_original[col] = cat_col
                            break
        else:
            X_encoded = X
            encoded_to_original = {c: c for c in X.columns}

        # Compute SHAP values on encoded data
        encoded_scores = self._compute_shap_scores(X_encoded, y)

        # Aggregate encoded scores back to original columns
        if cat_cols:
            scores = {}
            for enc_col, orig_col in encoded_to_original.items():
                if enc_col in encoded_scores:
                    scores[orig_col] = scores.get(orig_col, 0.0) + encoded_scores[enc_col]
            # Average the aggregated categorical scores by number of dummies
            cat_dummy_counts = {}
            for enc_col, orig_col in encoded_to_original.items():
                if orig_col in cat_cols and enc_col in encoded_scores:
                    cat_dummy_counts[orig_col] = cat_dummy_counts.get(orig_col, 0) + 1
            for orig_col, count in cat_dummy_counts.items():
                if count > 0:
                    scores[orig_col] = scores[orig_col] / count
        else:
            scores = encoded_scores

        selected_features = self._select_features(scores)

        # Create new prepared instance (immutable pattern)
        prepared = replace(self)
        prepared._scores = scores
        prepared._selected_features = selected_features
        prepared._is_prepared = True
        return prepared

    def _compute_shap_scores(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Compute mean absolute SHAP values for each feature using cross-validation.

        For time series data, this trains the model on each CV fold's training data
        and computes SHAP values on the test data, then averages across folds for
        robust importance estimates that prevent temporal data leakage.
        """
        try:
            import shap
        except ImportError:
            raise ImportError(
                "SHAP library is required for step_select_shap. " "Install with: pip install shap"
            )

        from sklearn.base import clone

        if self.model is None:
            raise ValueError("model parameter is required for SHAP-based selection")

        # Create CV splitter based on cv_type (time-series-safe by default; warns
        # on shuffled kfold; honours cv_gap for timeseries and blocked).
        cv = resolve_cv_splitter(
            cv_type=self.cv_type,
            n_splits=self.cv_folds,
            gap=getattr(self, "cv_gap", 0),
            random_state=self.random_state,
            step_name="StepSelectShap",
            initial=getattr(self, "cv_initial", None),
            assess=getattr(self, "cv_assess", None),
            skip=getattr(self, "cv_skip", 0),
            slice_limit=getattr(self, "cv_slice_limit", None),
            cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
        )

        # Collect SHAP importance scores across CV folds
        fold_importances = []

        # Tree-based model types for TreeExplainer
        tree_model_types = (
            "RandomForestRegressor",
            "RandomForestClassifier",
            "GradientBoostingRegressor",
            "GradientBoostingClassifier",
            "XGBRegressor",
            "XGBClassifier",
            "LGBMRegressor",
            "LGBMClassifier",
            "CatBoostRegressor",
            "CatBoostClassifier",
        )

        for train_idx, test_idx in cv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train = y.iloc[train_idx]

            # Clone and fit the model on training data
            fitted_model = clone(self.model)
            fitted_model.fit(X_train, y_train)

            model_class = fitted_model.__class__.__name__

            # Compute SHAP values on TEST data (prevents leakage)
            if model_class in tree_model_types:
                # Fix XGBoost 3.x base_score compatibility issue with SHAP
                import builtins

                original_float = builtins.float

                class FloatWrapper:
                    """Wrapper for float() that handles XGBoost's bracket notation."""

                    def __new__(cls, x):
                        if isinstance(x, str) and x.startswith("[") and x.endswith("]"):
                            return original_float(x.strip("[]"))
                        return original_float(x)

                    def __instancecheck__(cls, instance):
                        return isinstance(instance, original_float)

                if model_class in ("XGBRegressor", "XGBClassifier"):
                    builtins.float = FloatWrapper

                try:
                    explainer = shap.TreeExplainer(fitted_model)
                    shap_values = explainer.shap_values(X_test)
                finally:
                    builtins.float = original_float
            else:
                # Use KernelExplainer for other models
                # Use training data as background for explainer
                if self.shap_samples is not None and len(X_train) > self.shap_samples:
                    sample_indices = np.random.RandomState(self.random_state).choice(
                        len(X_train), size=self.shap_samples, replace=False
                    )
                    X_background = X_train.iloc[sample_indices]
                else:
                    X_background = X_train

                explainer = shap.KernelExplainer(fitted_model.predict, X_background)
                shap_values = explainer.shap_values(X_test)

            # Normalise SHAP output to a 2D (samples × features) array of
            # absolute values. SHAP produces three formats depending on version
            # and model type:
            #   list   — old SHAP: one array per class (multiclass/binary)
            #   3-D    — new SHAP: (samples, features, classes)
            #   2-D    — regression / already collapsed
            shap_values = np.abs(shap_values)
            if isinstance(shap_values, list):
                # Old format: average absolute values across classes
                shap_values = np.mean(shap_values, axis=0)
            elif shap_values.ndim == 3:
                # New format (samples, features, classes): collapse classes axis
                shap_values = shap_values.mean(axis=2)

            # Ensure 2D (samples × features)
            shap_values = np.atleast_2d(shap_values)
            if shap_values.shape[0] == X.shape[1] and shap_values.shape[1] != X.shape[1]:
                # Transpose if needed (features × samples → samples × features)
                shap_values = shap_values.T

            # Compute mean absolute SHAP value for each feature in this fold
            mean_abs_shap = shap_values.mean(axis=0)
            fold_importances.append(mean_abs_shap)

        # Average importance across folds (each is 1D array of n_features)
        avg_importance = np.mean(np.vstack(fold_importances), axis=0)
        scores = {col: float(score) for col, score in zip(X.columns, avg_importance)}
        return scores

    def _create_blocked_cv(self):
        """Create a blocked time series CV splitter with gap."""
        return BlockedTimeSeriesSplit(n_splits=self.cv_folds, gap=self.cv_gap)

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply feature selection to data."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        # Drop only candidate columns that were not selected
        # (preserves date, group, and other non-predictor columns)
        candidates = (
            set(self._scores.keys()) if hasattr(self, "_scores") and self._scores else set()
        )
        cols_to_drop = [
            c for c in data.columns if c in candidates and c not in self._selected_features
        ]
        return data.drop(columns=cols_to_drop)


@dataclass
class StepSelectPermutation(_SupervisedFilterMixin):
    """
    Select features using permutation importance with time series CV support.

    Uses sklearn's permutation_importance to compute feature importance by measuring
    the decrease in model performance when feature values are randomly shuffled.
    Model-agnostic and works with any sklearn-compatible model.

    IMPORTANT: By default, uses time series cross-validation (cv_type='timeseries')
    to prevent temporal data leakage. The model is trained on each CV fold's training
    data and permutation importance is computed on the test data, then averaged across
    folds for robust importance estimates.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable
    model : sklearn-compatible model
        Model specification to use. Will be cloned and fitted on each CV fold.
        Must have fit() and predict() methods.
    threshold : float, optional
        Minimum importance to keep feature. If None, uses top_n or top_p
    top_n : int, optional
        Keep top N features by importance
    top_p : float, optional
        Keep top proportion of features (e.g., 0.2 for top 20%)
    n_repeats : int, default=10
        Number of times to permute each feature per CV fold
    scoring : str or callable, optional
        Scoring metric to use. If None, uses model's default scorer.
        Examples: 'r2', 'neg_mean_squared_error', 'accuracy', 'roc_auc'
    cv_folds : int, default=5
        Number of cross-validation folds for importance estimation
    cv_type : str, default='timeseries'
        Type of cross-validation:
        - 'timeseries': TimeSeriesSplit (default, prevents temporal leakage)
        - 'blocked': BlockedTimeSeriesSplit with gap between train/test
        - 'kfold': Standard KFold (use only for non-time-series data)
    cv_gap : int, default=0
        Gap between train and test sets for 'blocked' cv_type
    n_jobs : int, optional
        Number of parallel jobs. Default: None (single job)
    random_state : int, optional
        Random seed for permutation and CV splits
    columns : selector, optional
        Which columns to score. If None, uses all except outcome
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from sklearn.ensemble import RandomForestRegressor
    >>> model = RandomForestRegressor(n_estimators=50, random_state=42)
    >>>
    >>> # Default: uses time series CV to prevent data leakage
    >>> rec = recipe(data, "y ~ .").step_select_permutation(
    ...     outcome='y', model=model, top_n=10, n_repeats=5
    ... )
    >>>
    >>> # Use blocked CV with gap for stronger temporal separation
    >>> rec = recipe(data, "y ~ .").step_select_permutation(
    ...     outcome='y', model=model, top_n=10,
    ...     cv_type='blocked', cv_gap=5
    ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    model: Any
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    n_repeats: int = 10
    scoring: Optional[Union[str, Callable]] = None
    cv_folds: int = 5
    cv_type: str = "timeseries"
    cv_gap: int = 0
    # Time-series CV windowing (time_series_cv-style); see StepSelectShap.
    cv_initial: Optional[int] = None
    cv_assess: Optional[int] = None
    cv_skip: int = 0
    cv_slice_limit: Optional[int] = None
    cv_window: str = "expanding"
    n_jobs: Optional[int] = None
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None
    combine: str = "and"

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        # Validate selection mode first
        _validate_selection_args(self)

        # Validate model (after selection mode validation)
        if self.model is None:
            raise ValueError("model parameter is required for permutation importance")

        if self.n_repeats <= 0:
            raise ValueError(f"n_repeats must be > 0, got {self.n_repeats}")

        if self.cv_folds < 1:
            raise ValueError(f"cv_folds must be >= 1, got {self.cv_folds}")

        if self.cv_type not in ("timeseries", "blocked", "kfold"):
            raise ValueError(
                f"cv_type must be 'timeseries', 'blocked', or 'kfold', got '{self.cv_type}'"
            )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by computing permutation importance and selecting features."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to score
        if self.columns is None:
            score_cols = _default_score_columns(data, self.outcome)
        elif isinstance(self.columns, str):
            score_cols = [self.columns]
        elif isinstance(self.columns, list):
            score_cols = self.columns
        elif callable(self.columns):
            score_cols = self.columns(data)
        else:
            raise TypeError(f"columns must be str, list, callable, or None")

        # Exclude outcome and datetime columns
        score_cols = [
            c
            for c in score_cols
            if c != self.outcome and not pd.api.types.is_datetime64_any_dtype(data[c])
        ]

        if len(score_cols) == 0:
            raise ValueError("No columns to score after excluding datetime columns")

        X = data[score_cols]

        # Auto-encode categorical/string columns for internal model fitting
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
        if cat_cols:
            import warnings

            warnings.warn(
                f"step_select_permutation: auto-encoding {len(cat_cols)} categorical column(s) "
                f"({cat_cols}) via one-hot encoding for internal model fitting.",
                UserWarning,
                stacklevel=2,
            )
            X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=True, dtype=float)
            # Build mapping from encoded columns back to original columns
            encoded_to_original = {}
            for col in X_encoded.columns:
                if col in X.columns:
                    encoded_to_original[col] = col
                else:
                    for cat_col in cat_cols:
                        if col.startswith(cat_col + "_"):
                            encoded_to_original[col] = cat_col
                            break
        else:
            X_encoded = X
            encoded_to_original = {c: c for c in X.columns}

        # Compute permutation importance on encoded data
        encoded_scores = self._compute_permutation_scores(X_encoded, y)

        # Aggregate encoded scores back to original columns
        if cat_cols:
            scores = {}
            for enc_col, orig_col in encoded_to_original.items():
                if enc_col in encoded_scores:
                    scores[orig_col] = scores.get(orig_col, 0.0) + encoded_scores[enc_col]
            # Average the aggregated categorical scores by number of dummies
            cat_dummy_counts = {}
            for enc_col, orig_col in encoded_to_original.items():
                if orig_col in cat_cols and enc_col in encoded_scores:
                    cat_dummy_counts[orig_col] = cat_dummy_counts.get(orig_col, 0) + 1
            for orig_col, count in cat_dummy_counts.items():
                if count > 0:
                    scores[orig_col] = scores[orig_col] / count
        else:
            scores = encoded_scores

        selected_features = self._select_features(scores)

        # Create new prepared instance (immutable pattern)
        prepared = replace(self)
        prepared._scores = scores
        prepared._selected_features = selected_features
        prepared._is_prepared = True
        return prepared

    def _compute_permutation_scores(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """
        Compute permutation importance for each feature using cross-validation.

        For time series data, this trains the model on each CV fold's training data
        and computes permutation importance on the test data, then averages across
        folds for robust importance estimates that prevent temporal data leakage.
        """
        from sklearn.inspection import permutation_importance
        from sklearn.base import clone

        if self.model is None:
            raise ValueError("model parameter is required for permutation importance")

        # Create CV splitter based on cv_type (time-series-safe by default; warns
        # on shuffled kfold; honours cv_gap for timeseries and blocked).
        cv = resolve_cv_splitter(
            cv_type=self.cv_type,
            n_splits=self.cv_folds,
            gap=getattr(self, "cv_gap", 0),
            random_state=self.random_state,
            step_name="StepSelectPermutation",
            initial=getattr(self, "cv_initial", None),
            assess=getattr(self, "cv_assess", None),
            skip=getattr(self, "cv_skip", 0),
            slice_limit=getattr(self, "cv_slice_limit", None),
            cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
        )

        # Collect importance scores across CV folds
        fold_importances = []

        for train_idx, test_idx in cv.split(X):
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

            # Clone and fit model on training data
            model = clone(self.model)
            model.fit(X_train, y_train)

            # Compute permutation importance on TEST data (prevents leakage)
            result = permutation_importance(
                model,
                X_test,
                y_test,
                n_repeats=self.n_repeats,
                scoring=self.scoring,
                n_jobs=self.n_jobs,
                random_state=self.random_state,
            )

            fold_importances.append(result.importances_mean)

        # Average importance across folds
        mean_importances = np.mean(fold_importances, axis=0)
        scores = {col: float(score) for col, score in zip(X.columns, mean_importances)}
        return scores

    def _create_blocked_cv(self):
        """Create a blocked time series CV splitter with gap."""
        return BlockedTimeSeriesSplit(n_splits=self.cv_folds, gap=self.cv_gap)

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply feature selection to data."""
        if self.skip:
            return data

        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        # Drop only candidate columns that were not selected
        # (preserves date, group, and other non-predictor columns)
        candidates = (
            set(self._scores.keys()) if hasattr(self, "_scores") and self._scores else set()
        )
        cols_to_drop = [
            c for c in data.columns if c in candidates and c not in self._selected_features
        ]
        return data.drop(columns=cols_to_drop)


# Helper functions for function-style API
def step_filter_anova(
    recipe,
    outcome: str,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    use_pvalue: bool = True,
    columns=None,
    skip: bool = False,
    id: Optional[str] = None,
    combine: str = "and",
    case_weights: Optional[str] = None,
):
    """Add ANOVA filter step to recipe."""
    step = StepFilterAnova(
        outcome=outcome,
        threshold=threshold,
        top_n=top_n,
        top_p=top_p,
        use_pvalue=use_pvalue,
        columns=columns,
        skip=skip,
        id=id,
        combine=combine,
        case_weights=case_weights,
    )
    recipe.steps.append(step)
    return recipe


def step_filter_rf_importance(
    recipe,
    outcome: str,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    trees: int = 100,
    mtry: Optional[int] = None,
    min_n: int = 2,
    random_state: Optional[int] = None,
    columns=None,
    skip: bool = False,
    id: Optional[str] = None,
    combine: str = "and",
    case_weights: Optional[str] = None,
):
    """Add Random Forest importance filter step to recipe."""
    step = StepFilterRfImportance(
        outcome=outcome,
        threshold=threshold,
        top_n=top_n,
        top_p=top_p,
        trees=trees,
        mtry=mtry,
        min_n=min_n,
        random_state=random_state,
        columns=columns,
        skip=skip,
        id=id,
        combine=combine,
        case_weights=case_weights,
    )
    recipe.steps.append(step)
    return recipe


def step_filter_mutual_info(
    recipe,
    outcome: str,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    n_neighbors: int = 3,
    random_state: Optional[int] = None,
    columns=None,
    skip: bool = False,
    id: Optional[str] = None,
    combine: str = "and",
    case_weights: Optional[str] = None,
):
    """Add mutual information filter step to recipe."""
    step = StepFilterMutualInfo(
        outcome=outcome,
        threshold=threshold,
        top_n=top_n,
        top_p=top_p,
        n_neighbors=n_neighbors,
        random_state=random_state,
        columns=columns,
        skip=skip,
        id=id,
        combine=combine,
        case_weights=case_weights,
    )
    recipe.steps.append(step)
    return recipe


def step_filter_roc_auc(
    recipe,
    outcome: str,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    multiclass_strategy: str = "ovr",
    columns=None,
    skip: bool = False,
    id: Optional[str] = None,
    combine: str = "and",
    case_weights: Optional[str] = None,
):
    """Add ROC AUC filter step to recipe."""
    step = StepFilterRocAuc(
        outcome=outcome,
        threshold=threshold,
        top_n=top_n,
        top_p=top_p,
        multiclass_strategy=multiclass_strategy,
        columns=columns,
        skip=skip,
        id=id,
        combine=combine,
        case_weights=case_weights,
    )
    recipe.steps.append(step)
    return recipe


def step_filter_chisq(
    recipe,
    outcome: str,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    method: str = "chisq",
    use_pvalue: bool = True,
    columns=None,
    skip: bool = False,
    id: Optional[str] = None,
    combine: str = "and",
    case_weights: Optional[str] = None,
    random_state: int = 0,
):
    """Add chi-squared/Fisher exact test filter step to recipe."""
    step = StepFilterChisq(
        outcome=outcome,
        threshold=threshold,
        top_n=top_n,
        top_p=top_p,
        method=method,
        use_pvalue=use_pvalue,
        columns=columns,
        skip=skip,
        id=id,
        combine=combine,
        case_weights=case_weights,
        random_state=random_state,
    )
    recipe.steps.append(step)
    return recipe


def step_select_shap(
    recipe,
    outcome: str,
    model: Any,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    shap_samples: Optional[int] = None,
    random_state: Optional[int] = None,
    columns=None,
    skip: bool = False,
    id: Optional[str] = None,
    combine: str = "and",
):
    """Add SHAP value-based feature selection step to recipe."""
    step = StepSelectShap(
        outcome=outcome,
        model=model,
        threshold=threshold,
        top_n=top_n,
        top_p=top_p,
        shap_samples=shap_samples,
        random_state=random_state,
        columns=columns,
        skip=skip,
        id=id,
        combine=combine,
    )
    recipe.steps.append(step)
    return recipe


def step_select_permutation(
    recipe,
    outcome: str,
    model: Any,
    threshold: Optional[float] = None,
    top_n: Optional[int] = None,
    top_p: Optional[float] = None,
    n_repeats: int = 10,
    scoring: Optional[Union[str, Callable]] = None,
    n_jobs: Optional[int] = None,
    random_state: Optional[int] = None,
    columns=None,
    skip: bool = False,
    id: Optional[str] = None,
    combine: str = "and",
):
    """Add permutation importance-based feature selection step to recipe."""
    step = StepSelectPermutation(
        outcome=outcome,
        model=model,
        threshold=threshold,
        top_n=top_n,
        top_p=top_p,
        n_repeats=n_repeats,
        scoring=scoring,
        n_jobs=n_jobs,
        random_state=random_state,
        columns=columns,
        skip=skip,
        id=id,
        combine=combine,
    )
    recipe.steps.append(step)
    return recipe
