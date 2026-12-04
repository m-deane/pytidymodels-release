"""Broom-style ``glance()`` and ``augment()`` for fitted models.

``glance()`` is one model-level row. Unpenalized ``linear_reg`` uses the
``broom::glance.lm`` columns and the same summaries R reports for ``lm``
(R-squared, adjusted R-squared, sigma, overall F, log-likelihood, AIC, BIC,
deviance, residual df, nobs). Other fits reuse the train rows of
``extract_outputs()``'s stats frame, widened to one row.

``augment()`` returns the original rows plus parsnip prediction columns
``.pred`` and, when the outcome is present, ``.resid`` (``y - .pred``, the
same residual broom stores in ``.resid``). ``.pred_lower`` / ``.pred_upper``
are added when ``predict(type="pred_int")`` or ``predict(type="conf_int")``
can produce them.
"""

from typing import Any, Optional

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

# Column order matches broom::glance.lm (broom 0.7+ ``df`` is the F numerator).
GLANCE_LM_COLUMNS = [
    "r.squared",
    "adj.r.squared",
    "sigma",
    "statistic",
    "p.value",
    "df",
    "logLik",
    "AIC",
    "BIC",
    "deviance",
    "df.residual",
    "nobs",
]

# extract_outputs() metric name -> broom glance name.
_STATS_RENAME = {
    "r_squared": "r.squared",
    "adj_r_squared": "adj.r.squared",
    "n_obs_train": "nobs",
    "aic": "AIC",
    "bic": "BIC",
    "log_likelihood": "logLik",
    "loglik": "logLik",
}

# Call metadata, not goodness-of-fit. Glance does not echo the fitting call.
_STATS_SKIP = {
    "formula",
    "model_type",
    "model_class",
    "inference_available",
    "train_start_date",
    "train_end_date",
}

_INTERVAL_TYPES = ("pred_int", "conf_int")
_PREDICT_ERRORS = (TypeError, ValueError, NotImplementedError, KeyError)


def glance(fit: Any) -> pd.DataFrame:
    """One-row model summary.

    Parameters
    ----------
    fit:
        A ``ModelFit``, ``WorkflowFit``, or anything else with
        ``extract_outputs()``.
    """
    model = _inner_model(fit)
    if _is_unpenalized_linear(model):
        lm_row = _glance_lm(model)
        if lm_row is not None:
            return lm_row
    if not hasattr(fit, "extract_outputs"):
        raise TypeError(
            "glance() supports fitted models with extract_outputs(). Got {0}.".format(
                type(fit).__name__
            )
        )
    _outputs, _coefficients, stats = fit.extract_outputs()
    return _glance_from_stats(stats, group_col=getattr(fit, "group_col", None))


def augment(fit: Any, new_data: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Original rows with ``.pred`` / ``.resid`` and intervals when available.

    Parameters
    ----------
    fit:
        A fitted ``ModelFit`` or ``WorkflowFit`` (anything with ``predict``).
    new_data:
        Rows to score. When omitted, the training frame stored on the fit
        is used. The input frame is not modified.

    A fit with no in-sample reconstruction (every stored fitted value is
    missing, as with ``chronos_reg``) does not forecast that training frame.
    ``.pred`` and ``.resid`` are missing on those rows. Any other
    ``new_data`` window is still scored with ``predict``.
    """
    if not hasattr(fit, "predict"):
        raise TypeError(
            "augment() supports fitted models with predict(). Got {0}.".format(type(fit).__name__)
        )
    source = new_data if new_data is not None else _training_frame(fit)
    if not isinstance(source, pd.DataFrame):
        raise TypeError("augment() expected a DataFrame, got {0}.".format(type(source).__name__))
    # Own the frame we add columns to. predict() is given this copy so a
    # caller-supplied ``new_data`` cannot be aliased or mutated.
    owned = source.copy()
    mode = _mode(fit)
    if mode == "classification":
        _attach_classification(fit, owned)
    else:
        _attach_regression(fit, owned)
    return owned


def _inner_model(fit: Any) -> Any:
    """WorkflowFit stores the parsnip fit on ``.fit``; ModelFit is itself."""
    inner = getattr(fit, "fit", None)
    if inner is not None and isinstance(getattr(inner, "fit_data", None), dict):
        return inner
    return fit


def _mode(fit: Any) -> str:
    model = _inner_model(fit)
    spec = getattr(model, "spec", None)
    mode = getattr(spec, "mode", None)
    if isinstance(mode, str) and mode:
        return mode
    return "regression"


def _is_unpenalized_linear(model: Any) -> bool:
    spec = getattr(model, "spec", None)
    if spec is None or getattr(spec, "model_type", None) != "linear_reg":
        return False
    penalty = getattr(spec, "args", {}).get("penalty")
    if penalty not in (None, 0, 0.0):
        return False
    return _y_and_fitted(model) is not None


def _y_and_fitted(model: Any) -> Optional[tuple[np.ndarray, np.ndarray]]:
    fit_data = getattr(model, "fit_data", None)
    if not isinstance(fit_data, dict):
        return None
    y = fit_data.get("y_train")
    fitted = fit_data.get("fitted")
    if y is None or fitted is None:
        return None
    y_arr = np.asarray(y, dtype=float).ravel()
    fitted_arr = np.asarray(fitted, dtype=float).ravel()
    if y_arr.shape != fitted_arr.shape or y_arr.size == 0:
        return None
    finite = np.isfinite(y_arr) & np.isfinite(fitted_arr)
    if not bool(finite.all()):
        y_arr = y_arr[finite]
        fitted_arr = fitted_arr[finite]
    if y_arr.size == 0:
        return None
    return y_arr, fitted_arr


def _rank_and_intercept(model: Any) -> tuple[int, bool]:
    """Design rank (including intercept) and whether an intercept was fit.

    Matches ``stats::lm``: ``broom::glance.lm``'s ``df`` is this rank minus
    the intercept indicator (the numerator df of the overall F).
    """
    fit_data = model.fit_data
    engine_model = fit_data.get("model")
    if (
        engine_model is not None
        and hasattr(engine_model, "df_model")
        and hasattr(engine_model, "k_constant")
    ):
        k_constant = int(engine_model.k_constant)
        rank = int(round(float(engine_model.df_model) + k_constant))
        return rank, k_constant > 0

    intercept = bool(getattr(model.spec, "args", {}).get("intercept", True))
    if engine_model is not None and hasattr(engine_model, "fit_intercept"):
        intercept = bool(engine_model.fit_intercept)
    n_features = fit_data.get("n_features")
    if n_features is None and engine_model is not None and hasattr(engine_model, "coef_"):
        n_features = int(np.asarray(engine_model.coef_).ravel().size)
    if n_features is None:
        n_features = 0
    rank = int(n_features) + (1 if intercept else 0)
    return rank, intercept


def _glance_lm(model: Any) -> Optional[pd.DataFrame]:
    pair = _y_and_fitted(model)
    if pair is None:
        return None
    y, fitted = pair
    n = int(y.size)
    rank, has_intercept = _rank_and_intercept(model)
    rss = float(np.sum((y - fitted) ** 2))
    if has_intercept:
        mss = float(np.sum((fitted - np.mean(fitted)) ** 2))
        df_int = 1
    else:
        mss = float(np.sum(fitted**2))
        df_int = 0
    df_resid = n - rank
    numdf = rank - df_int
    denom = mss + rss
    r_squared = float(mss / denom) if denom > 0 else np.nan
    if df_resid > 0 and np.isfinite(r_squared):
        adj = float(1 - (1 - r_squared) * ((n - df_int) / df_resid))
        sigma = float(np.sqrt(rss / df_resid))
    else:
        adj = np.nan
        sigma = np.nan
    if numdf > 0 and df_resid > 0 and rss > 0:
        statistic = float((mss / numdf) / (rss / df_resid))
        p_value = float(scipy_stats.f.sf(statistic, numdf, df_resid))
        df_value: Any = int(numdf)
    elif numdf > 0 and df_resid > 0 and rss == 0:
        statistic = np.inf
        p_value = 0.0
        df_value = int(numdf)
    else:
        statistic = np.nan
        p_value = np.nan
        df_value = pd.NA
    if n > 0 and rss > 0:
        log_lik = float(-0.5 * n * (np.log(2 * np.pi) + 1 - np.log(n) + np.log(rss)))
        edf = rank + 1
        aic = float(-2 * log_lik + 2 * edf)
        bic = float(-2 * log_lik + np.log(n) * edf)
    else:
        log_lik = np.nan
        aic = np.nan
        bic = np.nan
    row = {
        "r.squared": r_squared,
        "adj.r.squared": adj,
        "sigma": sigma,
        "statistic": statistic,
        "p.value": p_value,
        "df": df_value,
        "logLik": log_lik,
        "AIC": aic,
        "BIC": bic,
        "deviance": rss,
        "df.residual": int(df_resid) if df_resid >= 0 else pd.NA,
        "nobs": n,
    }
    return pd.DataFrame([row], columns=GLANCE_LM_COLUMNS)


def _glance_from_stats(stats: Any, group_col: Optional[str] = None) -> pd.DataFrame:
    if not isinstance(stats, pd.DataFrame) or len(stats) == 0 or "metric" not in stats.columns:
        return pd.DataFrame([{column: pd.NA for column in GLANCE_LM_COLUMNS}])
    frame = stats.copy()
    if "split" not in frame.columns:
        frame["split"] = ""
    frame["split"] = frame["split"].fillna("").astype(str)
    # In-sample summary only. Test rows appear after evaluate() and are not
    # part of broom::glance.
    frame = frame[frame["split"].isin(["train", ""])]
    if len(frame) == 0:
        return pd.DataFrame([{column: pd.NA for column in GLANCE_LM_COLUMNS}])
    split_on = _group_column(frame, group_col)
    if split_on is not None:
        rows = []
        for group, part in frame.groupby(split_on, sort=False):
            row = _pivot_metrics(part)
            row[split_on] = group
            rows.append(row)
        return pd.DataFrame(rows)
    return pd.DataFrame([_pivot_metrics(frame)])


def _group_column(frame: pd.DataFrame, group_col: Optional[str]) -> Optional[str]:
    """Column that distinguishes groups, when the stats frame has more than one."""
    if (
        isinstance(group_col, str)
        and group_col in frame.columns
        and frame[group_col].nunique(dropna=False) > 1
    ):
        return group_col
    if "group" in frame.columns and frame["group"].nunique(dropna=False) > 1:
        return "group"
    return None


def _pivot_metrics(frame: pd.DataFrame) -> dict[str, Any]:
    split_rank = {"train": 0, "": 1}
    best: dict[str, tuple[int, Any]] = {}
    metrics = frame["metric"].tolist()
    splits = frame["split"].tolist() if "split" in frame.columns else [""] * len(frame)
    values = frame["value"].tolist()
    for metric, split, value in zip(metrics, splits, values):
        metric_name = str(metric)
        if metric_name in _STATS_SKIP:
            continue
        name = _STATS_RENAME.get(metric_name, metric_name)
        split_name = str(split)
        score = split_rank.get(split_name, 9)
        previous = best.get(name)
        if previous is None or score < previous[0]:
            best[name] = (score, value)
    row = {name: value for name, (_score, value) in best.items()}
    if not row:
        return {column: pd.NA for column in GLANCE_LM_COLUMNS}
    ordered: dict[str, Any] = {}
    for column in GLANCE_LM_COLUMNS:
        if column in row:
            ordered[column] = row.pop(column)
    for column in sorted(row):
        ordered[column] = row[column]
    return ordered


def _training_frame(fit: Any) -> pd.DataFrame:
    raw = getattr(fit, "_raw_training_data", None)
    if isinstance(raw, pd.DataFrame):
        return raw
    model = _inner_model(fit)
    fit_data = getattr(model, "fit_data", None)
    if isinstance(fit_data, dict):
        for key in ("original_training_data", "_baked_training_data"):
            frame = fit_data.get(key)
            if isinstance(frame, pd.DataFrame):
                return frame
    raise TypeError("augment() needs new_data; this fit has no stored training frame.")


def _outcome_name(fit: Any) -> Optional[str]:
    model = _inner_model(fit)
    blueprint = getattr(model, "blueprint", None)
    name: Optional[str] = None
    if blueprint is not None and hasattr(blueprint, "roles"):
        outcomes = blueprint.roles.get("outcome") or []
        if len(outcomes) > 0:
            name = str(outcomes[0])
    elif isinstance(blueprint, dict) and blueprint.get("outcome_name"):
        name = str(blueprint["outcome_name"])
    if name is None:
        formula = getattr(blueprint, "formula", None) or getattr(fit, "formula", None)
        if isinstance(formula, str) and "~" in formula:
            name = formula.split("~", 1)[0].strip()
    if name and "[" in name:
        name = name.split("[", 1)[0]
    return name or None


def _aligned_series(values: Any, index: pd.Index) -> pd.Series:
    if isinstance(values, pd.Series):
        if values.index.equals(index):
            return values
        if len(values) == len(index):
            return pd.Series(np.asarray(values), index=index)
        return values.reindex(index)
    array = np.asarray(values)
    if array.ndim > 1:
        array = np.asarray(array).reshape(array.shape[0], -1)[:, 0]
    if array.shape[0] != len(index):
        raise ValueError(
            "augment() could not align {0} predictions to {1} rows.".format(
                array.shape[0], len(index)
            )
        )
    return pd.Series(array, index=index)


def _write_column(frame: pd.DataFrame, name: str, values: Any) -> None:
    if name in frame.columns and name not in (".pred", ".resid", ".pred_lower", ".pred_upper"):
        return
    frame[name] = _aligned_series(values, frame.index)


def _fitted_values(fit: Any) -> Optional[np.ndarray]:
    """In-sample fitted vector stored on the fit, when the engine kept one."""
    model = _inner_model(fit)
    fit_data = getattr(model, "fit_data", None)
    if not isinstance(fit_data, dict):
        return None
    fitted = fit_data.get("fitted")
    if fitted is None:
        return None
    return np.asarray(fitted, dtype=float).ravel()


def _no_insample_reconstruction(fit: Any) -> bool:
    """True when the engine stored fitted values and every one is missing.

    ``chronos_reg`` does this on purpose: fit keeps context and does not
    reconstruct the training window. ``predict`` on that window is a forecast
    (or an error when the window is longer than ``prediction_length``).
    """
    fitted = _fitted_values(fit)
    if fitted is None or fitted.size == 0:
        return False
    return not bool(np.isfinite(fitted).any())


def _is_training_frame(fit: Any, owned: pd.DataFrame) -> bool:
    """Whether ``owned`` is the training frame ``augment`` would score in-sample."""
    try:
        training = _training_frame(fit)
    except TypeError:
        return False
    if len(training) != len(owned):
        return False
    shared = [
        column
        for column in training.columns
        if column in owned.columns and not str(column).startswith(".")
    ]
    if not shared:
        return False
    left = training.loc[:, shared].reset_index(drop=True)
    right = owned.loc[:, shared].reset_index(drop=True)
    return bool(left.equals(right))


def _attach_regression(fit: Any, owned: pd.DataFrame) -> None:
    # Score the unmodified rows. Columns are attached only after both
    # predicts, so a second call cannot see ``.pred`` as a predictor.
    # A pretrained forecaster with no in-sample fit must not turn the
    # training window into a horizon forecast.
    if _no_insample_reconstruction(fit) and _is_training_frame(fit, owned):
        predictions = pd.DataFrame({".pred": np.full(len(owned), np.nan)}, index=owned.index)
        intervals = None
    else:
        predictions = fit.predict(owned)
        if not isinstance(predictions, pd.DataFrame):
            raise TypeError(
                "augment() expected predict() to return a DataFrame, got {0}.".format(
                    type(predictions).__name__
                )
            )
        has_bounds = ".pred_lower" in predictions.columns and ".pred_upper" in predictions.columns
        intervals = None if has_bounds else _interval_frame(fit, owned)
    for column in predictions.columns:
        if column.startswith(".pred") or column.startswith(".resid"):
            _write_column(owned, column, predictions[column])
    if intervals is not None:
        for column in intervals.columns:
            _write_column(owned, column, intervals[column])
    outcome = _outcome_name(fit)
    if (
        ".resid" not in owned.columns
        and ".pred" in owned.columns
        and outcome is not None
        and outcome in owned.columns
    ):
        owned[".resid"] = owned[outcome].to_numpy(dtype=float) - owned[".pred"].to_numpy(
            dtype=float
        )


def _attach_classification(fit: Any, owned: pd.DataFrame) -> None:
    frames = []
    for pred_type in ("prob", "class"):
        try:
            predictions = fit.predict(owned, type=pred_type)
        except _PREDICT_ERRORS:
            continue
        if isinstance(predictions, pd.DataFrame):
            frames.append(predictions)
    if not frames:
        _attach_regression(fit, owned)
        return
    for predictions in frames:
        for column in predictions.columns:
            if column not in owned.columns:
                _write_column(owned, column, predictions[column])


def _interval_frame(fit: Any, owned: pd.DataFrame) -> Optional[pd.DataFrame]:
    for pred_type in _INTERVAL_TYPES:
        try:
            predictions = fit.predict(owned, type=pred_type)
        except _PREDICT_ERRORS:
            continue
        if not isinstance(predictions, pd.DataFrame):
            continue
        columns = [
            column for column in (".pred_lower", ".pred_upper") if column in predictions.columns
        ]
        if columns:
            return predictions.loc[:, columns]
    return None
