"""Unified filter-score registry (R ``filtro`` style).

Every score function shares one signature::

    score_fn(data, outcome, columns=None, **options) -> pd.DataFrame

and returns a tidy frame with columns ``variable``, ``score`` and
``direction`` (``"maximize"`` or ``"minimize"``), one row per scored
predictor, in input column order. The outcome column is never scored, and
date/time columns are skipped. A predictor that a score cannot handle (for
example a categorical predictor for a correlation) gets ``NaN``.

Registered scores
-----------------
``cor_pearson``           absolute Pearson correlation with a numeric outcome.
``cor_spearman``          absolute Spearman rank correlation with a numeric outcome.
``aov_fstat``             ANOVA / F-regression F statistic (``step_filter_anova``).
``aov_pval``              ANOVA / F-regression p-value (minimize).
``roc_auc``               ``max(AUC, 1 - AUC)`` (``step_filter_roc_auc``).
``mutual_info``           k-NN mutual information (``step_filter_mutual_info``).
``info_gain``             entropy-based information gain, ``H(Y) - H(Y|X)`` in bits.
``gain_ratio``            ``info_gain / H(X)``.
``symmetrical_uncertainty`` ``2 * info_gain / (H(X) + H(Y))``.
``chisq_pval``            chi-squared test p-value (``step_filter_chisq``; minimize).
                          Needs a categorical predictor and outcome; any other
                          pair scores ``1.0`` (no evidence), as in the step.
``fisher_pval``           Fisher exact test p-value (``step_filter_chisq``; minimize).
``variance``              population variance (``ddof=0``, as ``select_auto.score_variance``)
                          of a numeric predictor; non-numeric predictors score ``NaN``.
                          Unsupervised: the outcome is never read.
``imp_rf``                random-forest impurity importance (``step_filter_rf_importance``).
``imp_rf_permutation``    random-forest permutation importance
                          (``sklearn.inspection.permutation_importance``) on a
                          chronological hold-out tail. This is marginal
                          permutation importance, not partykit's conditional
                          importance.
``imp_rf_conditional``    conditional permutation importance (Strobl et al. 2008,
                          the idea behind ``party::varimp(conditional=TRUE)``).
                          Same forest and hold-out as ``imp_rf_permutation``, but
                          each predictor is permuted only within strata of the
                          predictors correlated with it, so a predictor that
                          merely proxies a true driver is not credited for the
                          driver's signal. The strata are quantile bins of the
                          correlated covariates, not partykit's tree-partition
                          grid.

The ``info_gain`` / ``gain_ratio`` / ``symmetrical_uncertainty`` scores
discretize numeric columns (predictor and, for a numeric outcome, the outcome)
into ``n_bins`` equal-frequency bins (default 10). Categorical columns are used
as they are.

``compute_filter_scores(data, outcome, scores)`` returns a wide table (one row
per predictor, one column per score) that the predictor-selection steps use.

Case weights
------------
Every score accepts ``case_weights="<column>"``: a non-negative numeric column
that is never scored. Zero-weight rows are dropped; if the remaining weights
are all equal the unweighted score is returned exactly; otherwise weights are
normalised to sum to the number of positive-weight rows and enter as:

- ``cor_pearson``: weighted Pearson correlation; ``cor_spearman``: weighted
  Pearson correlation of the (unweighted) ranks.
- ``aov_fstat`` / ``aov_pval``: weighted-least-squares F / weighted one-way ANOVA.
- ``roc_auc``: ``sklearn.metrics.roc_auc_score(sample_weight=...)``.
- ``mutual_info``: approximation -- sklearn's k-NN estimator has no weights, so
  rows are systematically resampled with probability proportional to weight.
- ``info_gain`` / ``gain_ratio`` / ``symmetrical_uncertainty``: entropies from
  weighted bin frequencies (the bins themselves are unweighted quantiles).
- ``chisq_pval``: chi-squared on weighted cell counts; ``fisher_pval``: Fisher
  on rounded weighted counts (2x2 exact; r x c is a seeded Monte-Carlo
  Fisher-Freeman-Halton p-value, see ``step_filter_chisq``).
- ``variance``: weighted population variance ``sum(w (x - m_w)^2) / sum(w)``.
- ``imp_rf``: ``RandomForest.fit(sample_weight=...)``; ``imp_rf_permutation``:
  weighted fit and weighted permutation scoring.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "FilterScore",
    "FILTER_SCORES",
    "list_filter_scores",
    "get_filter_score",
    "score_filter",
    "compute_filter_scores",
    "score_cor_pearson",
    "score_cor_spearman",
    "score_variance",
    "score_aov_fstat",
    "score_aov_pval",
    "score_roc_auc",
    "score_mutual_info",
    "score_info_gain",
    "score_gain_ratio",
    "score_symmetrical_uncertainty",
    "score_chisq_pval",
    "score_fisher_pval",
    "score_imp_rf",
    "score_imp_rf_permutation",
    "score_imp_rf_conditional",
    "bind_scores",
    "fill_safe_values",
    "rank_best_score",
]


@dataclass(frozen=True)
class FilterScore:
    """One registry entry: name, score function, direction and a short description."""

    name: str
    fn: Callable[..., pd.DataFrame]
    direction: str
    description: str


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)


def _candidate_columns(
    data: pd.DataFrame,
    outcome: str,
    columns: Optional[Sequence[str]],
    case_weights: Optional[str] = None,
):
    if outcome not in data.columns:
        raise ValueError(f"Outcome '{outcome}' not found in data")
    if columns is None:
        cols = []
        for c in data.columns:
            if c == outcome or c == case_weights:
                continue
            dtype = data[c].dtype
            if pd.api.types.is_datetime64_any_dtype(dtype) or pd.api.types.is_timedelta64_dtype(
                dtype
            ):
                continue
            cols.append(c)
        return cols
    if isinstance(columns, str):
        columns = [columns]
    missing = [c for c in columns if c not in data.columns]
    if missing:
        raise ValueError(f"Columns not found in data: {missing}")
    # The outcome and the case-weight column are never scored.
    return [c for c in columns if c != outcome and c != case_weights]


def _weights_view(data: pd.DataFrame, outcome: str, cols, case_weights: Optional[str]):
    """``(data_used, weights)`` for a score: see the module docstring (Case weights)."""
    if case_weights is None:
        return data, None
    from types import SimpleNamespace

    from py_recipes.steps.filter_supervised import (
        _apply_case_weights,
        _validate_case_weights_arg,
    )

    holder = SimpleNamespace(case_weights=case_weights, outcome=outcome)
    _validate_case_weights_arg(holder)
    data_used, _, weights = _apply_case_weights(holder, data, list(cols) or [outcome])
    return data_used, weights


def _weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    mx = float(np.sum(w * x))
    my = float(np.sum(w * y))
    sxy = float(np.sum(w * (x - mx) * (y - my)))
    sxx = float(np.sum(w * (x - mx) ** 2))
    syy = float(np.sum(w * (y - my) ** 2))
    if sxx <= 0 or syy <= 0:
        return np.nan
    return sxy / np.sqrt(sxx * syy)


def _frame(columns: Sequence[str], values: Mapping[str, float], direction: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "variable": list(columns),
            "score": [float(values.get(c, np.nan)) for c in columns],
            "direction": [direction] * len(columns),
        }
    )


def _step_scores(
    step_cls, data, outcome, cols, case_weights=None, **step_kwargs
) -> Dict[str, float]:
    """Score ``cols`` with a Wave-1 supervised filter step and read its ``scores_``."""
    if not cols:
        return {}
    step = step_cls(
        outcome=outcome, top_p=1.0, columns=list(cols), case_weights=case_weights, **step_kwargs
    )
    keep = list(cols) + [outcome] + ([case_weights] if case_weights is not None else [])
    prepared = step.prep(data.loc[:, keep], training=True)
    table = prepared.scores_
    return dict(zip(table["variable"], table["score"].astype(float)))


def _classes_if_discrete(data: pd.DataFrame, outcome: str, max_levels: int) -> pd.DataFrame:
    """Copy of ``data`` with a few-level integer-coded numeric outcome turned into class labels.

    Only the classification scorers (``roc_auc``, ``chisq_pval``, ``fisher_pval``) call this:
    a numeric 0/1 outcome would otherwise be read as a regression target and score as no
    evidence. Continuous or many-level numeric outcomes, and non-numeric ones, are returned
    unchanged, as are the scores that treat a numeric outcome as a regression target.
    """
    y = data[outcome]
    if not _is_numeric(y):
        return data
    values = y.dropna()
    if not (0 < values.nunique() <= max_levels and bool(np.all(np.mod(values, 1) == 0))):
        return data
    out = data.copy()
    out[outcome] = y.map(lambda v: None if pd.isna(v) else "class_{0}".format(int(v)))
    return out


def _abs_corr(data, outcome, cols, method: str, case_weights=None) -> Dict[str, float]:
    data, weights = _weights_view(data, outcome, cols, case_weights)
    y = data[outcome]
    out: Dict[str, float] = {}
    if not _is_numeric(y):
        return {c: np.nan for c in cols}
    for c in cols:
        x = data[c]
        if not _is_numeric(x):
            out[c] = np.nan
            continue
        pair = pd.DataFrame({"x": x.astype(float), "y": y.astype(float)})
        if weights is not None:
            pair["w"] = weights
        pair = pair.dropna()
        if len(pair) < 3 or pair["x"].nunique() < 2 or pair["y"].nunique() < 2:
            out[c] = np.nan
            continue
        if weights is not None:
            if method == "spearman":
                xs, ys = pair["x"].rank().to_numpy(), pair["y"].rank().to_numpy()
            else:
                xs, ys = pair["x"].to_numpy(), pair["y"].to_numpy()
            out[c] = abs(float(_weighted_corr(xs, ys, pair["w"].to_numpy(dtype=float))))
            continue
        if method == "spearman":
            r = np.corrcoef(pair["x"].rank().to_numpy(), pair["y"].rank().to_numpy())[0, 1]
        else:
            r = np.corrcoef(pair["x"].to_numpy(), pair["y"].to_numpy())[0, 1]
        out[c] = abs(float(r))
    return out


def _discretize(series: pd.Series, n_bins: int) -> pd.Series:
    """Equal-frequency bins for a numeric series; categorical series pass through."""
    if _is_numeric(series) and series.nunique(dropna=True) > n_bins:
        return pd.qcut(series.astype(float), q=n_bins, labels=False, duplicates="drop")
    return series


def _entropy(labels: pd.Series, weights: Optional[pd.Series] = None) -> float:
    if weights is not None:
        mass = weights.groupby(labels, observed=True).sum().to_numpy(dtype=float)
        p = mass / mass.sum()
        p = p[p > 0]
        return float(-(p * np.log2(p)).sum())
    p = labels.value_counts(normalize=True, dropna=True).to_numpy(dtype=float)
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def _conditional_entropy(y: pd.Series, x: pd.Series, weights: Optional[pd.Series] = None) -> float:
    """H(Y | X) in bits (weighted by ``weights`` when given)."""
    total = 0.0
    n = len(y)
    w_total = float(weights.sum()) if weights is not None else None
    for _, idx in x.groupby(x, observed=True).groups.items():
        if weights is None:
            total += len(idx) / n * _entropy(y.loc[idx])
        else:
            w_g = weights.loc[idx]
            total += float(w_g.sum()) / w_total * _entropy(y.loc[idx], w_g)
    return total


def _info_theoretic(
    data, outcome, cols, kind: str, n_bins: int, case_weights=None
) -> Dict[str, float]:
    if int(n_bins) < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    data, weights = _weights_view(data, outcome, cols, case_weights)
    out: Dict[str, float] = {}
    for c in cols:
        pair = pd.DataFrame({"x": data[c], "y": data[outcome]})
        if weights is not None:
            pair["w"] = weights
        pair = pair.dropna()
        if len(pair) < 2:
            out[c] = np.nan
            continue
        xd = _discretize(pair["x"], int(n_bins)).reset_index(drop=True)
        yd = _discretize(pair["y"], int(n_bins)).reset_index(drop=True)
        wd = pair["w"].reset_index(drop=True).astype(float) if weights is not None else None
        h_y = _entropy(yd, wd)
        h_x = _entropy(xd, wd)
        gain = max(h_y - _conditional_entropy(yd, xd, wd), 0.0)
        if kind == "info_gain":
            out[c] = gain
        elif kind == "gain_ratio":
            out[c] = gain / h_x if h_x > 0 else np.nan
        else:
            denom = h_x + h_y
            out[c] = 2.0 * gain / denom if denom > 0 else np.nan
    return out


# ---------------------------------------------------------------------------
# Score functions (one shared signature)
# ---------------------------------------------------------------------------


def score_cor_pearson(data, outcome, columns=None, case_weights=None, **options) -> pd.DataFrame:
    """Absolute (optionally case-weighted) Pearson correlation with a numeric outcome."""
    cols = _candidate_columns(data, outcome, columns, case_weights)
    return _frame(cols, _abs_corr(data, outcome, cols, "pearson", case_weights), "maximize")


def score_cor_spearman(data, outcome, columns=None, case_weights=None, **options) -> pd.DataFrame:
    """Absolute (optionally case-weighted) Spearman rank correlation with a numeric outcome."""
    cols = _candidate_columns(data, outcome, columns, case_weights)
    return _frame(cols, _abs_corr(data, outcome, cols, "spearman", case_weights), "maximize")


def score_variance(data, outcome, columns=None, case_weights=None, **options) -> pd.DataFrame:
    """Population variance (``ddof=0``, optionally case-weighted) of each numeric predictor."""
    cols = _candidate_columns(data, outcome, columns, case_weights)
    data, weights = _weights_view(data, outcome, cols, case_weights)
    out: Dict[str, float] = {}
    for c in cols:
        x = data[c]
        if not _is_numeric(x):
            out[c] = np.nan
            continue
        frame = pd.DataFrame({"x": x.astype(float)})
        if weights is not None:
            frame["w"] = weights
        frame = frame.dropna()
        if frame.empty:
            out[c] = np.nan
        elif weights is None:
            out[c] = float(np.var(frame["x"].to_numpy()))
        else:
            xv, wv = frame["x"].to_numpy(), frame["w"].to_numpy(dtype=float)
            mean = float(np.sum(wv * xv) / np.sum(wv))
            out[c] = float(np.sum(wv * (xv - mean) ** 2) / np.sum(wv))
    return _frame(cols, out, "maximize")


def score_aov_fstat(data, outcome, columns=None, case_weights=None, **options) -> pd.DataFrame:
    """ANOVA / F-regression F statistic (via ``step_filter_anova``)."""
    from py_recipes.steps.filter_supervised import StepFilterAnova

    cols = _candidate_columns(data, outcome, columns, case_weights)
    return _frame(
        cols,
        _step_scores(StepFilterAnova, data, outcome, cols, case_weights, use_pvalue=False),
        "maximize",
    )


def score_aov_pval(data, outcome, columns=None, case_weights=None, **options) -> pd.DataFrame:
    """ANOVA / F-regression p-value (via ``step_filter_anova``). Lower is better."""
    from py_recipes.steps.filter_supervised import StepFilterAnova

    cols = _candidate_columns(data, outcome, columns, case_weights)
    neg_log = _step_scores(StepFilterAnova, data, outcome, cols, case_weights, use_pvalue=True)
    return _frame(cols, {k: 10.0 ** (-v) for k, v in neg_log.items()}, "minimize")


def score_roc_auc(
    data, outcome, columns=None, multiclass_strategy="ovr", case_weights=None, **options
):
    """``max(AUC, 1 - AUC)`` per predictor (via ``step_filter_roc_auc``)."""
    from py_recipes.steps.filter_supervised import StepFilterRocAuc

    cols = _candidate_columns(data, outcome, columns, case_weights)
    data = _classes_if_discrete(data, outcome, 2)
    values = _step_scores(
        StepFilterRocAuc,
        data,
        outcome,
        cols,
        case_weights,
        multiclass_strategy=multiclass_strategy,
    )
    return _frame(cols, values, "maximize")


def score_mutual_info(
    data, outcome, columns=None, n_neighbors=3, random_state=0, case_weights=None, **options
):
    """k-NN mutual information (via ``step_filter_mutual_info``)."""
    from py_recipes.steps.filter_supervised import StepFilterMutualInfo

    cols = _candidate_columns(data, outcome, columns, case_weights)
    values = _step_scores(
        StepFilterMutualInfo,
        data,
        outcome,
        cols,
        case_weights,
        n_neighbors=n_neighbors,
        random_state=random_state,
    )
    return _frame(cols, values, "maximize")


def score_info_gain(
    data, outcome, columns=None, n_bins=10, case_weights=None, **options
) -> pd.DataFrame:
    """Information gain ``H(Y) - H(Y|X)`` in bits after equal-frequency discretization."""
    cols = _candidate_columns(data, outcome, columns, case_weights)
    return _frame(
        cols, _info_theoretic(data, outcome, cols, "info_gain", n_bins, case_weights), "maximize"
    )


def score_gain_ratio(
    data, outcome, columns=None, n_bins=10, case_weights=None, **options
) -> pd.DataFrame:
    """Gain ratio ``info_gain / H(X)`` after equal-frequency discretization."""
    cols = _candidate_columns(data, outcome, columns, case_weights)
    return _frame(
        cols, _info_theoretic(data, outcome, cols, "gain_ratio", n_bins, case_weights), "maximize"
    )


def score_symmetrical_uncertainty(
    data, outcome, columns=None, n_bins=10, case_weights=None, **options
):
    """Symmetrical uncertainty ``2 * info_gain / (H(X) + H(Y))`` (0-1)."""
    cols = _candidate_columns(data, outcome, columns, case_weights)
    values = _info_theoretic(data, outcome, cols, "symmetrical_uncertainty", n_bins, case_weights)
    return _frame(cols, values, "maximize")


def score_chisq_pval(data, outcome, columns=None, case_weights=None, **options) -> pd.DataFrame:
    """Chi-squared test p-value (via ``step_filter_chisq``). Lower is better."""
    from py_recipes.steps.filter_supervised import StepFilterChisq

    cols = _candidate_columns(data, outcome, columns, case_weights)
    data = _classes_if_discrete(data, outcome, 10)
    neg_log = _step_scores(
        StepFilterChisq, data, outcome, cols, case_weights, method="chisq", use_pvalue=True
    )
    return _frame(cols, {k: 10.0 ** (-v) for k, v in neg_log.items()}, "minimize")


def score_fisher_pval(data, outcome, columns=None, case_weights=None, **options) -> pd.DataFrame:
    """Fisher exact test p-value (via ``step_filter_chisq``). Lower is better.

    ``random_state`` (default 0) seeds the Monte-Carlo p-value on r x c tables.
    """
    from py_recipes.steps.filter_supervised import StepFilterChisq

    cols = _candidate_columns(data, outcome, columns, case_weights)
    data = _classes_if_discrete(data, outcome, 10)
    neg_log = _step_scores(
        StepFilterChisq,
        data,
        outcome,
        cols,
        case_weights,
        method="fisher",
        use_pvalue=True,
        random_state=options.get("random_state", 0),
    )
    return _frame(cols, {k: 10.0 ** (-v) for k, v in neg_log.items()}, "minimize")


def score_imp_rf(
    data,
    outcome,
    columns=None,
    trees=100,
    mtry=None,
    min_n=2,
    random_state=0,
    case_weights=None,
    **options,
) -> pd.DataFrame:
    """Random-forest impurity importance (via ``step_filter_rf_importance``)."""
    from py_recipes.steps.filter_supervised import StepFilterRfImportance

    cols = _candidate_columns(data, outcome, columns, case_weights)
    values = _step_scores(
        StepFilterRfImportance,
        data,
        outcome,
        cols,
        case_weights,
        trees=trees,
        mtry=mtry,
        min_n=min_n,
        random_state=random_state,
    )
    return _frame(cols, values, "maximize")


def _fit_rf_holdout(data, outcome, cols, num_cols, trees, holdout, random_state, case_weights):
    """Fit a forest on the head of the rows; return it with the hold-out tail.

    Returns ``(model, num_cols, X_te, y_te, w_te)``. ``holdout=0`` (or a tail
    that would leave fewer than 5 training rows) evaluates in-sample.
    """
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

    if not 0 <= float(holdout) < 1:
        raise ValueError(f"holdout must be in [0, 1), got {holdout}")
    data, weights = _weights_view(data, outcome, cols, case_weights)
    frame = data.loc[:, num_cols + [outcome]]
    if weights is not None:
        frame = frame.assign(__w__=weights)
    frame = frame.dropna()
    w_all = frame.pop("__w__").to_numpy(dtype=float) if weights is not None else None
    y = frame[outcome]
    X = frame[num_cols].to_numpy(dtype=float)
    classification = not _is_numeric(y)
    n = len(frame)
    n_test = int(round(n * float(holdout)))
    split = n - n_test if (n_test > 0 and n - n_test >= 5) else None
    if split is not None:
        X_tr, y_tr, X_te, y_te = X[:split], y.iloc[:split], X[split:], y.iloc[split:]
        w_tr = None if w_all is None else w_all[:split]
        w_te = None if w_all is None else w_all[split:]
    else:
        X_tr, y_tr, X_te, y_te = X, y, X, y
        w_tr = w_te = w_all
    model_cls = RandomForestClassifier if classification else RandomForestRegressor
    model = model_cls(n_estimators=int(trees), random_state=random_state)
    if w_tr is None:
        model.fit(X_tr, y_tr)
    else:
        model.fit(X_tr, y_tr, sample_weight=w_tr)
    return model, num_cols, X_te, y_te, w_te


def score_imp_rf_permutation(
    data,
    outcome,
    columns=None,
    trees=100,
    n_repeats=5,
    holdout=0.25,
    random_state=0,
    case_weights=None,
    **options,
) -> pd.DataFrame:
    """Random-forest permutation importance on a chronological hold-out tail.

    A random forest is fit on the first ``1 - holdout`` share of rows and
    ``sklearn.inspection.permutation_importance`` is computed on the last
    ``holdout`` share (row order is respected, so no future rows train the
    forest). ``holdout=0`` scores in-sample. Numeric predictors only; other
    columns get ``NaN``.
    """
    from sklearn.inspection import permutation_importance

    cols = _candidate_columns(data, outcome, columns, case_weights)
    num_cols = [c for c in cols if _is_numeric(data[c])]
    if not 0 <= float(holdout) < 1:
        raise ValueError(f"holdout must be in [0, 1), got {holdout}")
    if not num_cols:
        return _frame(cols, {}, "maximize")
    model, num_cols, X_te, y_te, w_te = _fit_rf_holdout(
        data, outcome, cols, num_cols, trees, holdout, random_state, case_weights
    )
    perm_kwargs = {} if w_te is None else {"sample_weight": w_te}
    result = permutation_importance(
        model, X_te, y_te, n_repeats=int(n_repeats), random_state=random_state, **perm_kwargs
    )
    values = dict(zip(num_cols, result.importances_mean.astype(float)))
    return _frame(cols, values, "maximize")


def score_imp_rf_conditional(
    data,
    outcome,
    columns=None,
    trees=100,
    n_repeats=5,
    holdout=0.25,
    threshold=0.2,
    n_bins=3,
    max_covariates=3,
    random_state=0,
    case_weights=None,
    **options,
) -> pd.DataFrame:
    """Conditional permutation importance (Strobl et al. 2008) of a random forest.

    The forest and the chronological hold-out are the ones
    ``score_imp_rf_permutation`` uses. For each numeric predictor ``j`` the
    covariates are the other numeric predictors whose absolute Pearson
    correlation with ``j`` (on the hold-out rows) is at least ``threshold``;
    the ``max_covariates`` most correlated are kept. Each covariate is cut into
    ``n_bins`` equal-frequency bins, the cross of the bins defines the strata,
    and ``j`` is permuted only among rows of the same stratum. The importance
    is the drop in the forest's score (R^2, or accuracy for a class outcome)
    averaged over ``n_repeats`` permutations. A predictor with no correlated
    covariate is permuted marginally, so it scores like ``imp_rf_permutation``.

    The strata are quantile bins, not partykit's tree-derived grid, so this is
    an approximation of ``party::varimp(conditional = TRUE)``. Deterministic
    for a fixed ``random_state``. Numeric predictors only; other columns get
    ``NaN``.
    """
    if not 0 <= float(threshold) <= 1:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if int(n_bins) < 2:
        raise ValueError(f"n_bins must be >= 2, got {n_bins}")
    if int(max_covariates) < 1:
        raise ValueError(f"max_covariates must be >= 1, got {max_covariates}")
    cols = _candidate_columns(data, outcome, columns, case_weights)
    num_cols = [c for c in cols if _is_numeric(data[c])]
    if not num_cols:
        return _frame(cols, {}, "maximize")
    model, num_cols, X_te, y_te, w_te = _fit_rf_holdout(
        data, outcome, cols, num_cols, trees, holdout, random_state, case_weights
    )
    score_kwargs = {} if w_te is None else {"sample_weight": w_te}
    baseline = float(model.score(X_te, y_te, **score_kwargs))
    # One correlation row per predictor, computed on demand: memory stays O(n * p) for
    # wide frames instead of the O(p ** 2) a full predictor-by-predictor matrix needs.
    centred = X_te - X_te.mean(axis=0)
    norms = np.sqrt((centred**2).sum(axis=0))
    rng = np.random.default_rng(random_state)
    values: Dict[str, float] = {}
    for j, name in enumerate(num_cols):
        with np.errstate(divide="ignore", invalid="ignore"):
            row = (centred.T @ centred[:, j]) / (norms * norms[j])
        strength = np.abs(np.nan_to_num(row, nan=0.0, posinf=0.0, neginf=0.0))
        strength[j] = -1.0
        order = [k for k in np.argsort(-strength, kind="stable") if strength[k] >= threshold]
        covariates = order[: int(max_covariates)]
        if covariates:
            keys = np.zeros(len(X_te), dtype=np.int64)
            for k in covariates:
                ranks = pd.Series(X_te[:, k]).rank(method="first").to_numpy()
                bins = np.minimum(
                    ((ranks - 1) * int(n_bins) / len(ranks)).astype(np.int64), n_bins - 1
                )
                keys = keys * int(n_bins) + bins
            groups = [np.flatnonzero(keys == key) for key in np.unique(keys)]
        else:
            groups = [np.arange(len(X_te))]
        drops = []
        for _ in range(int(n_repeats)):
            X_perm = X_te.copy()
            for idx in groups:
                X_perm[idx, j] = X_te[rng.permutation(idx), j]
            drops.append(baseline - float(model.score(X_perm, y_te, **score_kwargs)))
        values[name] = float(np.mean(drops))
    return _frame(cols, values, "maximize")


FILTER_SCORES: Dict[str, FilterScore] = {
    entry.name: entry
    for entry in (
        FilterScore("cor_pearson", score_cor_pearson, "maximize", "absolute Pearson correlation"),
        FilterScore(
            "cor_spearman", score_cor_spearman, "maximize", "absolute Spearman correlation"
        ),
        FilterScore("variance", score_variance, "maximize", "population variance (ddof=0)"),
        FilterScore("aov_fstat", score_aov_fstat, "maximize", "ANOVA / F-regression F statistic"),
        FilterScore("aov_pval", score_aov_pval, "minimize", "ANOVA / F-regression p-value"),
        FilterScore("roc_auc", score_roc_auc, "maximize", "max(AUC, 1 - AUC)"),
        FilterScore("mutual_info", score_mutual_info, "maximize", "k-NN mutual information"),
        FilterScore("info_gain", score_info_gain, "maximize", "entropy information gain (bits)"),
        FilterScore("gain_ratio", score_gain_ratio, "maximize", "information gain ratio"),
        FilterScore(
            "symmetrical_uncertainty",
            score_symmetrical_uncertainty,
            "maximize",
            "symmetrical uncertainty",
        ),
        FilterScore("chisq_pval", score_chisq_pval, "minimize", "chi-squared test p-value"),
        FilterScore("fisher_pval", score_fisher_pval, "minimize", "Fisher exact test p-value"),
        FilterScore("imp_rf", score_imp_rf, "maximize", "random-forest impurity importance"),
        FilterScore(
            "imp_rf_permutation",
            score_imp_rf_permutation,
            "maximize",
            "random-forest permutation importance (hold-out tail)",
        ),
        FilterScore(
            "imp_rf_conditional",
            score_imp_rf_conditional,
            "maximize",
            "random-forest conditional permutation importance (Strobl et al.)",
        ),
    )
}


def list_filter_scores() -> pd.DataFrame:
    """Registry table: ``name``, ``direction``, ``description``."""
    return pd.DataFrame(
        {
            "name": list(FILTER_SCORES),
            "direction": [e.direction for e in FILTER_SCORES.values()],
            "description": [e.description for e in FILTER_SCORES.values()],
        }
    )


def get_filter_score(name: str) -> FilterScore:
    """Registry entry for ``name``; raises ``ValueError`` for an unknown score."""
    try:
        return FILTER_SCORES[name]
    except KeyError:
        raise ValueError(
            f"unknown filter score {name!r}. Choose from: {', '.join(FILTER_SCORES)}"
        ) from None


def score_filter(
    name: str, data: pd.DataFrame, outcome: str, columns=None, **options
) -> pd.DataFrame:
    """Run one registered score; returns the tidy ``variable/score/direction`` frame."""
    return get_filter_score(name).fn(data, outcome, columns, **options)


def compute_filter_scores(
    data: pd.DataFrame,
    outcome: str,
    scores: Sequence[str],
    columns: Optional[Sequence[str]] = None,
    options: Optional[Mapping[str, Mapping[str, Any]]] = None,
    case_weights: Optional[str] = None,
) -> pd.DataFrame:
    """Wide score table: index = predictor, one column per requested score.

    ``options`` maps a score name to keyword options for that score (for
    example ``{"imp_rf": {"trees": 200}}``). ``case_weights`` names a case-weight
    column passed to every score (never scored itself).
    """
    options = dict(options or {})
    unknown_opts = [k for k in options if k not in scores]
    if unknown_opts:
        raise ValueError(f"options given for scores not requested: {unknown_opts}")
    cols = _candidate_columns(data, outcome, columns, case_weights)
    parts: List[pd.Series] = []
    for name in scores:
        opts = dict(options.get(name, {}))
        if case_weights is not None:
            opts["case_weights"] = case_weights
        tidy = score_filter(name, data, outcome, cols, **opts)
        parts.append(pd.Series(tidy["score"].to_numpy(), index=tidy["variable"], name=name))
    if not parts:
        return pd.DataFrame(index=pd.Index(cols, name="variable"))
    table = pd.concat(parts, axis=1).reindex(cols)
    table.index.name = "variable"
    return table


# ---------------------------------------------------------------------------
# Score-table utilities (filtro ``bind_scores`` / ``fill_safe_value(s)`` /
# ``rank_best_score_*``)
# ---------------------------------------------------------------------------

_TIE_METHODS = ("min", "max", "dense", "average", "first")


def bind_scores(
    scores: "Mapping[str, pd.DataFrame] | Sequence[pd.DataFrame]",
    names: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Bind several tidy score frames into one wide predictor x score table.

    Mirrors filtro's ``bind_scores()``: each input is a tidy frame as returned
    by a registered score (``variable``, ``score``, ``direction``). The result
    has one row per predictor (outer join, first-seen order) and one column
    per score; a predictor missing from a score gets ``NaN``.

    Parameters
    ----------
    scores : mapping or sequence of DataFrame
        ``{name: tidy_frame}``, or a sequence of tidy frames (then ``names``
        is required).
    names : sequence of str, optional
        Column names for a sequence input; must match its length.

    Returns
    -------
    pandas.DataFrame
        Index ``variable``; columns are the score names. The direction of each
        score is stored in ``result.attrs["directions"]`` and used by
        :func:`fill_safe_values` and :func:`rank_best_score`.

    Raises
    ------
    ValueError
        On duplicate names, a missing/mismatched ``names``, or a frame without
        ``variable`` and ``score`` columns.

    Examples
    --------
    >>> s1 = score_filter("cor_pearson", df, "y")           # doctest: +SKIP
    >>> s2 = score_filter("aov_pval", df, "y")              # doctest: +SKIP
    >>> bind_scores({"cor_pearson": s1, "aov_pval": s2})    # doctest: +SKIP
    """
    if isinstance(scores, Mapping):
        if names is not None:
            raise ValueError("pass either a mapping or `names`, not both")
        names = list(scores)
        frames = list(scores.values())
    else:
        frames = list(scores)
        if names is None or len(names) != len(frames):
            raise ValueError("`names` must be given with one name per score frame")
        names = list(names)
    dup = sorted({n for n in names if names.count(n) > 1})
    if dup:
        raise ValueError(f"duplicate score names: {dup}")
    series, directions = [], {}
    for name, frame in zip(names, frames):
        if not {"variable", "score"} <= set(frame.columns):
            raise ValueError(f"score frame {name!r} needs 'variable' and 'score' columns")
        if frame["variable"].duplicated().any():
            raise ValueError(f"score frame {name!r} has duplicate variables")
        series.append(
            pd.Series(frame["score"].to_numpy(dtype=float), index=frame["variable"], name=name)
        )
        if "direction" in frame.columns and len(frame):
            directions[name] = str(frame["direction"].iloc[0])
    order = list(dict.fromkeys(v for s in series for v in s.index))
    wide = pd.concat(series, axis=1).reindex(order) if series else pd.DataFrame(index=order)
    wide.index.name = "variable"
    wide.attrs["directions"] = directions
    return wide


def _resolve_directions(
    table: pd.DataFrame, directions: Optional[Mapping[str, str]]
) -> Dict[str, str]:
    """Direction per score column: explicit > ``table.attrs`` > registry name."""
    explicit = dict(directions or {})
    from_attrs = dict(table.attrs.get("directions", {}))
    out: Dict[str, str] = {}
    for col in table.columns:
        d = explicit.get(col) or from_attrs.get(col)
        if d is None and col in FILTER_SCORES:
            d = FILTER_SCORES[col].direction
        if d not in ("maximize", "minimize"):
            raise ValueError(
                f"cannot determine the direction of score {col!r}: pass "
                "directions={'" + str(col) + "': 'maximize'|'minimize'}"
            )
        out[col] = d
    return out


def fill_safe_values(
    scores: pd.DataFrame, directions: Optional[Mapping[str, str]] = None
) -> pd.DataFrame:
    """Replace missing and infinite scores by a safe, finite value (per direction).

    Mirrors filtro's ``fill_safe_value()`` / ``fill_safe_values()``. For each
    score column, with the finite observed values as reference:

    * ``NaN`` and infinities on the *worst* side (``-inf`` when maximizing,
      ``+inf`` when minimizing) become the worst finite value (the minimum
      when maximizing, the maximum when minimizing);
    * infinities on the *best* side (for example the ``inf`` an ANOVA
      ``-log10 p`` score gets for ``p = 0``) become the best finite value.

    A column with no finite value is returned unchanged (still ``NaN``).
    filtro's exact replacement constants are not documented in detail; this
    implements the documented intent (worst-case fill so a missing score can
    never look good).

    Parameters
    ----------
    scores : DataFrame
        Wide table, e.g. from :func:`bind_scores` or
        :func:`compute_filter_scores` (one column per score).
    directions : mapping, optional
        ``{score: "maximize"|"minimize"}``. Defaults to
        ``scores.attrs["directions"]`` and then the registry direction of the
        column name.

    Returns
    -------
    pandas.DataFrame
        A filled copy; the input is not modified.

    Raises
    ------
    ValueError
        If a column's direction cannot be determined.
    """
    dirs = _resolve_directions(scores, directions)
    out = scores.copy()
    for col, direction in dirs.items():
        values = out[col].astype(float)
        finite = values[np.isfinite(values)]
        if finite.empty:
            continue
        best = finite.max() if direction == "maximize" else finite.min()
        worst = finite.min() if direction == "maximize" else finite.max()
        best_inf = np.inf if direction == "maximize" else -np.inf
        filled = values.copy()
        filled[values == best_inf] = best
        filled[values.isna() | (values == -best_inf)] = worst
        out[col] = filled
    out.attrs = dict(scores.attrs)
    return out


def rank_best_score(
    scores: pd.DataFrame,
    directions: Optional[Mapping[str, str]] = None,
    ties: str = "min",
    fill_safe: bool = True,
) -> pd.DataFrame:
    """Rank predictors by their best scores, without desirability functions.

    Mirrors filtro's ``rank_best_score_min()`` / ``rank_best_score_dense()``
    for a whole score table: every score is ranked in its own direction
    (rank 1 is best), the per-score ranks are averaged, and predictors are
    sorted by that mean rank.

    Parameters
    ----------
    scores : DataFrame
        Wide table, index = predictor (see :func:`bind_scores`).
    directions : mapping, optional
        As in :func:`fill_safe_values`.
    ties : {"min", "dense", "max", "average", "first"}, default "min"
        Tie handling within each score (``"min"`` is R's ``min_rank``,
        ``"dense"`` is ``dense_rank``). The overall ``rank`` always uses
        ``"min"``.
    fill_safe : bool, default True
        Apply :func:`fill_safe_values` first, so a missing score ranks last.
        If False, a missing score gets a ``NaN`` rank, the mean rank is
        ``NaN`` and the predictor sorts last.

    Returns
    -------
    pandas.DataFrame
        Columns ``variable``, ``rank_<score>`` per score, ``mean_rank`` and
        ``rank``; sorted best first.

    Raises
    ------
    ValueError
        For an unknown ``ties`` or an undeterminable direction.
    """
    if ties not in _TIE_METHODS:
        raise ValueError(f"ties must be one of {_TIE_METHODS}, got {ties!r}")
    dirs = _resolve_directions(scores, directions)
    table = fill_safe_values(scores, dirs) if fill_safe else scores
    ranks = pd.DataFrame(index=table.index)
    for col, direction in dirs.items():
        ranks[f"rank_{col}"] = (
            table[col]
            .astype(float)
            .rank(method=ties, ascending=(direction == "minimize"), na_option="keep")
        )
    ranks["mean_rank"] = ranks.mean(axis=1, skipna=False)
    ranks["rank"] = ranks["mean_rank"].rank(method="min", na_option="keep")
    out = ranks.rename_axis("variable").reset_index()
    out = out.sort_values(["mean_rank", "variable"], kind="stable", na_position="last")
    out = out.reset_index(drop=True)
    for col in out.columns[1:]:
        if col != "mean_rank" and out[col].notna().all() and ties != "average":
            out[col] = out[col].astype(int)
    return out
