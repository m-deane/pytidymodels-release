"""Importance of each predictor across resample splits.

Each split is fit on its analysis rows only. Importance is scored on the
assessment rows, so the holdout is never used to fit the model or the recipe.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, r2_score

from py_rsample import time_series_cv, vfold_cv

from py_sensitivity.core import sensitivity
from py_sensitivity.exceptions import SensitivityError

_METHODS = ("pfi", "lofo", "shap")
_DETAIL_COLUMNS = [
    "split_id",
    "window_start",
    "window_end",
    "variable",
    "importance",
    "rank",
]
_SUMMARY_COLUMNS = ["variable", "mean", "sd", "cv", "mean_rank", "rank_sd"]


@dataclass
class ImportanceStability:
    """Per-split importance and the across-split summary.

    ``detail`` is one row per split and variable. ``summary`` is one row per
    variable with the mean, sample standard deviation, coefficient of
    variation, mean rank, and rank standard deviation.
    """

    detail: pd.DataFrame
    summary: pd.DataFrame
    method: str

    def __repr__(self) -> str:
        return "ImportanceStability(method=%r, splits=%s, variables=%s)" % (
            self.method,
            int(self.detail["split_id"].nunique()) if len(self.detail) else 0,
            int(self.summary.shape[0]),
        )


def importance_over_resamples(
    resample_results_or_workflow: Any,
    resamples: Any = None,
    method: str = "pfi",
    groups: Optional[Dict[str, Sequence[str]]] = None,
    n_repeats: int = 5,
    metric: Optional[str] = None,
    random_state: Optional[int] = 42,
) -> ImportanceStability:
    """Score predictor importance on every resample split.

    Parameters
    ----------
    resample_results_or_workflow:
        An unfitted ``Workflow``, a ``TuneResults`` (its ``.workflow`` and
        ``.resamples`` are used), or a ``WorkflowFit`` whose ``.workflow``
        is refit on each analysis split. A fitted object is never scored
        on the rows it was trained on.
    resamples:
        Iterable of rsample splits. Required unless the first argument
        already carries ``.resamples``.
    method:
        ``"pfi"`` (grouped permutation), ``"lofo"`` (refit on the analysis
        rows with the variable removed), or ``"shap"`` (mean absolute
        linear contribution on the assessment rows).
    groups:
        ``{"name": [columns...]}``. Members of a group are permuted or
        dropped together and reported as one variable. Columns not listed
        stay as their own variables.
    n_repeats:
        Permutation repeats for ``method="pfi"``.
    metric:
        Sklearn-style score name. ``None`` uses R². Higher-is-better scores
        make a positive importance mean the variable helped.
    random_state:
        Seed for permutation draws.

    Raises
    ------
    SensitivityError
        When, in some split's assessment rows, every analysed predictor is
        constant or all-NaN. This is what a point-in-time ``VintageCV`` with
        ``future_predictors='persistence'`` or ``'unavailable'`` produces: the
        test predictors are flattened or blanked, so importance is undefined
        and would otherwise read as ``0.0`` or fail with an opaque
        "0 sample(s)" error. The message names the split and the
        ``future_predictors`` value. A split where only some predictors are
        flattened (for example ``known_in_advance=[...]`` keeps one varying)
        is scored normally; the flattened ones read as zero importance.
    """
    if method not in _METHODS:
        raise ValueError("method must be one of %s, got %r" % (", ".join(_METHODS), method))
    workflow, splits = _resolve_inputs(resample_results_or_workflow, resamples)
    split_list = list(splits)
    if not split_list:
        raise ValueError("resamples produced no splits")

    normalized_groups = _normalize_groups(groups)
    rows: List[dict] = []
    for index, split in enumerate(split_list):
        analysis = _frame(split, "analysis", "training")
        assessment = _frame(split, "assessment", "testing")
        if len(analysis) == 0 or len(assessment) == 0:
            raise ValueError("split %s has an empty analysis or assessment window" % index)
        _check_group_columns(normalized_groups, analysis)
        target = _infer_target(workflow, analysis)
        _check_assessment_predictors(
            assessment,
            _analysed_predictors(workflow, assessment, target),
            _split_id(split, index),
            _future_predictors_of(split, splits),
        )
        fitted = workflow.fit(analysis)
        if method == "pfi":
            scored = _pfi_rows(
                fitted,
                assessment,
                target,
                normalized_groups,
                n_repeats,
                metric,
                random_state,
            )
        elif method == "lofo":
            scored = _lofo_rows(workflow, analysis, assessment, target, normalized_groups, metric)
        else:
            scored = _shap_rows(fitted, analysis, assessment, target, normalized_groups)
        window_start, window_end = _window_bounds(assessment)
        split_id = _split_id(split, index)
        scored = scored.sort_values("importance", ascending=False).reset_index(drop=True)
        for rank, record in enumerate(scored.itertuples(index=False), start=1):
            rows.append(
                {
                    "split_id": split_id,
                    "window_start": window_start,
                    "window_end": window_end,
                    "variable": record.variable,
                    "importance": float(record.importance),
                    "rank": rank,
                }
            )

    detail = pd.DataFrame(rows, columns=_DETAIL_COLUMNS)
    summary = _summarize(detail)
    return ImportanceStability(detail=detail, summary=summary, method=method)


def _resolve_inputs(obj: Any, resamples: Any) -> Tuple[Any, Any]:
    if (
        resamples is None
        and getattr(obj, "resamples", None) is not None
        and hasattr(obj, "workflow")
    ):
        workflow = obj.workflow
        if hasattr(workflow, "fit") and hasattr(workflow, "spec"):
            return workflow, obj.resamples
    if hasattr(obj, "workflow") and hasattr(obj, "fit") and not hasattr(obj, "spec"):
        # WorkflowFit: refit the stored specification. Do not score the
        # already-fitted model, which saw every training row.
        if resamples is None:
            raise ValueError(
                "resamples is required when passing a WorkflowFit; "
                "the stored fit is not reused on assessment rows"
            )
        return obj.workflow, resamples
    if hasattr(obj, "spec") and callable(getattr(obj, "fit", None)):
        if resamples is None:
            raise ValueError("resamples is required when passing a Workflow")
        return obj, resamples
    raise TypeError(
        "Expected a Workflow, WorkflowFit, or resample result with .workflow "
        "and .resamples. Got %s." % type(obj).__name__
    )


def _future_predictors_of(split: Any, resamples: Any = None) -> str:
    """The ``future_predictors`` policy behind a split, as text for messages.

    Read from the split (``VintageRSplit.split`` or the split itself), then from
    the resamples object. A callable policy is shown as ``callable``; a
    non-vintage split gives ``n/a``.
    """
    for holder in (getattr(split, "split", None), split, resamples):
        value = getattr(holder, "future_predictors", None)
        if value is not None:
            return "callable" if callable(value) else str(value)
    return "n/a"


def _analysed_predictors(workflow: Any, data: pd.DataFrame, target: str) -> List[str]:
    """Numeric, non-datetime, non-target columns the workflow predicts from.

    With an explicit formula (no ``.``) only the columns it names are kept, so
    an unrelated numeric column in the frame cannot hide a flattened predictor.
    """
    columns = _feature_columns(data, target)
    preprocessor = getattr(workflow, "preprocessor", None)
    if isinstance(preprocessor, str) and "~" in preprocessor:
        right = preprocessor.split("~", 1)[1]
        if not re.search(r"(?<![\w.])\.(?![\w.])", right):
            named = set(re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", right))
            columns = [column for column in columns if column in named]
    return columns


def _check_assessment_predictors(
    assessment: pd.DataFrame,
    variables: Sequence[str],
    split_id: Any,
    future_predictors: str = "n/a",
) -> None:
    """Refuse a split whose analysed predictors are ALL constant or all-NaN.

    Importance is undefined when nothing varies in the scored rows. If even one
    analysed predictor varies the split is valid and this does nothing (no
    error, no warning). Shared by :func:`importance_over_resamples` and the
    ``BacktestResults.sensitivity`` readers.

    Raises
    ------
    SensitivityError
        Naming ``split_id`` and ``future_predictors=<value>``.
    """
    columns = [column for column in variables if column in assessment.columns]
    if not columns:
        return
    if any(assessment[column].nunique(dropna=True) > 1 for column in columns):
        return
    raise SensitivityError(
        "split %s: every analysed predictor (%s) is constant or all-NaN in the assessment "
        "rows (future_predictors=%s), so importance is undefined. "
        "future_predictors='unavailable' blanks and 'persistence' flattens the test "
        "predictors. Use future_predictors='first_release' or list the predictors "
        "known ahead of time in known_in_advance=[...]."
        % (split_id, ", ".join(map(str, columns)), future_predictors)
    )


def _frame(split: Any, primary: str, alias: str) -> pd.DataFrame:
    method = getattr(split, primary, None) or getattr(split, alias, None)
    if method is None:
        raise TypeError("split does not provide %s()" % primary)
    frame = method()
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("%s() did not return a DataFrame" % primary)
    return frame


def _split_id(split: Any, index: int) -> Any:
    inner = getattr(split, "split", None)
    ident = getattr(inner, "id", None)
    if ident is None:
        ident = getattr(split, "id", None)
    if ident is None:
        return index + 1
    return ident


def _window_bounds(frame: pd.DataFrame) -> Tuple[Any, Any]:
    for column in frame.columns:
        if pd.api.types.is_datetime64_any_dtype(frame[column]):
            return frame[column].min(), frame[column].max()
    return pd.NaT, pd.NaT


def _infer_target(workflow: Any, data: pd.DataFrame) -> str:
    preprocessor = getattr(workflow, "preprocessor", None)
    formula = (
        preprocessor if isinstance(preprocessor, str) else getattr(preprocessor, "formula", None)
    )
    if isinstance(formula, str) and "~" in formula:
        target = formula.split("~", 1)[0].strip()
        if target in data.columns:
            return target
    raise ValueError(
        "Could not read the outcome column from the workflow formula. "
        "Use a formula such as 'y ~ .' or 'y ~ x1 + x2'."
    )


def _normalize_groups(groups: Optional[Dict[str, Sequence[str]]]) -> Optional[Dict[str, List[str]]]:
    if groups is None:
        return None
    if not isinstance(groups, dict) or not groups:
        raise ValueError("groups must be a non-empty dict of name -> columns")
    normalized = {}
    for name, columns in groups.items():
        if not isinstance(name, str) or not name:
            raise ValueError("group names must be non-empty strings")
        members = list(columns)
        if not members:
            raise ValueError("group %r has no columns" % name)
        normalized[name] = members
    return normalized


def _check_group_columns(groups: Optional[Dict[str, List[str]]], data: pd.DataFrame) -> None:
    if not groups:
        return
    missing = []
    for name, members in groups.items():
        for member in members:
            if member not in data.columns:
                missing.append("%s:%s" % (name, member))
    if missing:
        raise ValueError(
            "groups references columns missing from the split: %s" % ", ".join(missing)
        )


def _feature_columns(data: pd.DataFrame, target: str) -> List[str]:
    columns = []
    for name in data.columns:
        if name == target:
            continue
        if pd.api.types.is_datetime64_any_dtype(data[name]):
            continue
        if pd.api.types.is_numeric_dtype(data[name]):
            columns.append(name)
    return columns


def _units(
    feature_columns: Sequence[str], groups: Optional[Dict[str, List[str]]]
) -> List[Tuple[str, List[str]]]:
    if not groups:
        return [(column, [column]) for column in feature_columns]
    used = set()
    units = []
    available = set(feature_columns)
    for name, members in groups.items():
        unknown = [member for member in members if member not in available]
        if unknown:
            raise ValueError(
                "group %r includes predictors that are not numeric features: %s"
                % (name, ", ".join(unknown))
            )
        used.update(members)
        units.append((name, list(members)))
    for column in feature_columns:
        if column not in used:
            units.append((column, [column]))
    return units


def _score_predictions(y_true: np.ndarray, y_pred: np.ndarray, metric: Optional[str]) -> float:
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    if int(mask.sum()) < 2:
        raise SensitivityError("fewer than 2 finite assessment rows to score")
    y_true = y_true[mask]
    y_pred = y_pred[mask]
    name = "r2" if metric is None else metric
    if name in ("r2", "r_squared"):
        return float(r2_score(y_true, y_pred))
    if name in ("neg_mean_squared_error", "neg_mse"):
        return float(-mean_squared_error(y_true, y_pred))
    if name in ("neg_root_mean_squared_error", "rmse", "neg_rmse"):
        return float(-np.sqrt(mean_squared_error(y_true, y_pred)))
    raise ValueError(
        "metric %r is not supported. Use 'r2', 'neg_mean_squared_error', or 'rmse'." % metric
    )


def _predict_vector(fitted: Any, data: pd.DataFrame) -> np.ndarray:
    predicted = fitted.predict(data)
    if isinstance(predicted, pd.DataFrame):
        if ".pred" in predicted.columns:
            return predicted[".pred"].to_numpy(dtype=float)
        numeric = predicted.select_dtypes(include=[np.number])
        if numeric.shape[1] == 1:
            return numeric.iloc[:, 0].to_numpy(dtype=float)
    return np.asarray(predicted, dtype=float).ravel()


def _align(y: np.ndarray, yhat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = min(len(y), len(yhat))
    return y[-n:], yhat[-n:]


def _pfi_rows(
    fitted: Any,
    assessment: pd.DataFrame,
    target: str,
    groups: Optional[Dict[str, List[str]]],
    n_repeats: int,
    metric: Optional[str],
    random_state: Optional[int],
) -> pd.DataFrame:
    result = sensitivity(
        fitted,
        assessment,
        method="pfi",
        n_repeats=n_repeats,
        metric=metric,
        groups=groups,
        random_state=random_state,
        exclude_deterministic=True,
    )
    frame = result.scores.rename(columns={"feature": "variable"})
    return frame[["variable", "importance"]]


def _lofo_rows(
    workflow: Any,
    analysis: pd.DataFrame,
    assessment: pd.DataFrame,
    target: str,
    groups: Optional[Dict[str, List[str]]],
    metric: Optional[str],
) -> pd.DataFrame:
    baseline_fit = workflow.fit(analysis)
    y = assessment[target].to_numpy(dtype=float)
    baseline = _score_predictions(*_align(y, _predict_vector(baseline_fit, assessment)), metric)
    rows = []
    for name, members in _units(_feature_columns(analysis, target), groups):
        reduced_workflow = _without_columns(workflow, members, replace)
        reduced_fit = reduced_workflow.fit(analysis.drop(columns=members))
        reduced_score = _score_predictions(
            *_align(
                assessment.drop(columns=members)[target].to_numpy(dtype=float),
                _predict_vector(reduced_fit, assessment.drop(columns=members)),
            ),
            metric,
        )
        rows.append({"variable": name, "importance": baseline - reduced_score})
    return pd.DataFrame(rows)


def _without_columns(workflow: Any, members: Sequence[str], replace: Any) -> Any:
    preprocessor = getattr(workflow, "preprocessor", None)
    if not isinstance(preprocessor, str) or "~" not in preprocessor:
        return workflow
    left, right = preprocessor.split("~", 1)
    if "." in right.split("+"):
        return workflow
    terms = [term.strip() for term in right.split("+")]
    if any(term == "." for term in terms):
        return workflow
    kept = []
    for term in terms:
        bare = term.replace(" ", "")
        if bare in members or (bare.startswith("I(") and any(member in bare for member in members)):
            continue
        kept.append(term)
    if not kept:
        raise ValueError("leaving out %s removes every predictor" % list(members))
    return replace(workflow, preprocessor="%s~ %s" % (left, " + ".join(kept)))


def _shap_rows(
    fitted: Any,
    analysis: pd.DataFrame,
    assessment: pd.DataFrame,
    target: str,
    groups: Optional[Dict[str, List[str]]],
) -> pd.DataFrame:
    coefficients = _linear_coefficients(fitted)
    if not coefficients:
        raise SensitivityError(
            "method='shap' needs a linear coefficient table from extract_outputs(). "
            "Tree and raw-path models are not covered by this estimator."
        )
    rows = []
    for name, members in _units(_feature_columns(analysis, target), groups):
        total = np.zeros(len(assessment), dtype=float)
        used = False
        for member in members:
            if member not in coefficients or member not in assessment.columns:
                continue
            center = float(analysis[member].mean())
            total = total + np.abs(
                (assessment[member].to_numpy(dtype=float) - center) * coefficients[member]
            )
            used = True
        if not used:
            raise SensitivityError(
                "no linear coefficient for %r; shap importance needs the fitted terms" % name
            )
        rows.append({"variable": name, "importance": float(np.nanmean(total))})
    return pd.DataFrame(rows)


# Model types whose extract_outputs() coefficient table holds feature
# importances (gain / impurity) in the coefficient column, not slopes.
_NON_LINEAR_COEFFICIENT_MODELS = frozenset(
    {
        "decision_tree",
        "rand_forest",
        "boost_tree",
        "bag_tree",
        "extra_trees",
    }
)


def _linear_coefficients(fitted: Any) -> Dict[str, float]:
    model_fit = getattr(fitted, "fit", fitted)
    model_type = getattr(getattr(model_fit, "spec", None), "model_type", None)
    if model_type in _NON_LINEAR_COEFFICIENT_MODELS:
        return {}
    try:
        _outputs, coefficients, _stats = fitted.extract_outputs()
    except Exception:
        return {}
    if coefficients is None or not isinstance(coefficients, pd.DataFrame) or coefficients.empty:
        return {}
    name_col = "variable" if "variable" in coefficients.columns else None
    value_col = "coefficient" if "coefficient" in coefficients.columns else None
    if name_col is None or value_col is None:
        if "term" in coefficients.columns and "estimate" in coefficients.columns:
            name_col, value_col = "term", "estimate"
        else:
            return {}
    mapped = {}
    for _idx, row in coefficients.iterrows():
        name = str(row[name_col])
        if name.lower() in {"intercept", "(intercept)", "const"}:
            continue
        try:
            mapped[name] = float(row[value_col])
        except (TypeError, ValueError):
            continue
    return mapped


def build_importance_resamples(data: pd.DataFrame, max_splits: int = 5):
    """Time-series splits when a datetime column exists, otherwise v-fold.

    Assessment rows are disjoint from that split's analysis rows. ``max_splits``
    caps how many windows are returned.
    """
    if max_splits < 2:
        raise ValueError("max_splits must be at least 2")
    n = len(data)
    if n < 12:
        raise ValueError("need at least 12 rows to score importance on held-out splits")

    date_cols = [
        column for column in data.columns if pd.api.types.is_datetime64_any_dtype(data[column])
    ]
    if date_cols:
        assess = max(4, n // (max_splits + 2))
        initial = n - assess * max_splits
        if initial < 8:
            initial = max(8, n // 2)
            assess = max(4, (n - initial) // max_splits)
        if initial + assess > n:
            assess = n - initial
        return time_series_cv(
            data,
            date_column=date_cols[0],
            initial=int(initial),
            assess=int(assess),
            slice_limit=int(max_splits),
        )

    folds = min(int(max_splits), max(2, n // 8))
    return vfold_cv(data, v=folds)


def _summarize(detail: pd.DataFrame) -> pd.DataFrame:
    grouped = detail.groupby("variable", sort=False)
    summary = grouped.agg(
        mean=("importance", "mean"),
        sd=("importance", lambda values: float(values.std(ddof=1))),
        mean_rank=("rank", "mean"),
        rank_sd=("rank", lambda values: float(values.std(ddof=1))),
    ).reset_index()
    summary["cv"] = summary["sd"] / summary["mean"].abs().where(summary["mean"].abs() > 0)
    summary = summary.sort_values(["mean_rank", "variable"]).reset_index(drop=True)
    return summary[_SUMMARY_COLUMNS]
