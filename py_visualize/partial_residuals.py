"""Partial residuals for models with additive coefficients.

The partial residual of term ``j`` is ``residual + b_j * x_j``. ``x_j`` is the
column of the design matrix the model was fitted on (after the recipe), and
``b_j`` is that term's coefficient. A model with no additive terms raises
:class:`NoAdditiveTermsError`.
"""

from __future__ import annotations

import warnings
from typing import List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from py_hardhat import forge
from statsmodels.nonparametric.smoothers_lowess import lowess

INTERCEPT_NAMES = {"(Intercept)", "Intercept", "intercept", "const"}

TIDY_COLUMNS = ["term", "x", "partial_residual", "component", "split"]


class NoAdditiveTermsError(ValueError):
    """Raised when a fit has no additive coefficient terms."""


def partial_residuals(
    fit,
    data: pd.DataFrame,
    term: Optional[str] = None,
    split: str = "train",
) -> pd.DataFrame:
    """Return a tidy partial-residual frame for one fitted workflow.

    Parameters
    ----------
    fit
        A ``WorkflowFit`` or ``ModelFit``.
    data
        Rows for ``split`` only. The helper does not look up any other rows.
    term
        One additive term. Omit it to return every additive term.
    split
        Label stored on every row. ``"train"`` or ``"test"``.

    Returns
    -------
    DataFrame
        Columns ``term``, ``x``, ``partial_residual``, ``component``, ``split``.
    """
    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test', got {0!r}".format(split))
    if not isinstance(data, pd.DataFrame) or data.empty:
        raise ValueError(
            "partial_residuals requires a non-empty DataFrame of {0} rows".format(split)
        )

    model_fit = _model_fit(fit)
    if not _has_additive_estimator(model_fit):
        raise NoAdditiveTermsError(_no_terms_message(_model_type(fit)))

    prepared = _prepare(fit, data)
    design, outcome = _design_matrix(model_fit, prepared, data)
    coefficients = _coefficient_map(model_fit)
    available = [
        name for name in coefficients if name in design.columns and name not in INTERCEPT_NAMES
    ]
    if not available:
        raise NoAdditiveTermsError(_no_terms_message(_model_type(fit)))

    chosen = available if term is None else [term]
    if term is not None and term not in available:
        raise ValueError(
            "Term {0!r} is not an additive term on this fit. Available terms: {1}.".format(
                term, ", ".join(available)
            )
        )

    yhat = _aligned_prediction(model_fit, design)
    y = outcome.to_numpy(dtype=float)
    if len(yhat) != len(y):
        raise ValueError(
            "Could not align residuals with the design matrix "
            "({0} predictions, {1} outcome rows).".format(len(yhat), len(y))
        )
    residual = y - yhat

    rows = []
    for name in chosen:
        x = design[name].to_numpy(dtype=float)
        component = coefficients[name] * x
        partial = residual + component
        for i in range(len(x)):
            if not (np.isfinite(x[i]) and np.isfinite(partial[i]) and np.isfinite(component[i])):
                continue
            rows.append(
                {
                    "term": name,
                    "x": float(x[i]),
                    "partial_residual": float(partial[i]),
                    "component": float(component[i]),
                    "split": split,
                }
            )
    if not rows:
        raise ValueError("No finite rows were available for partial residuals.")
    return pd.DataFrame(rows, columns=TIDY_COLUMNS)


def smoother_xy(
    x: Sequence[float], y: Sequence[float], frac: float = 0.4
) -> Tuple[List[float], List[float]]:
    """LOWESS smoother on ``(x, y)``. A straight line is used when LOWESS fails."""
    xs = np.asarray(list(x), dtype=float)
    ys = np.asarray(list(y), dtype=float)
    mask = np.isfinite(xs) & np.isfinite(ys)
    xs, ys = xs[mask], ys[mask]
    if len(xs) == 0:
        return [], []
    if len(xs) < 3:
        return xs.tolist(), ys.tolist()
    order = np.argsort(xs, kind="mergesort")
    xs, ys = xs[order], ys[order]
    try:
        smoothed = lowess(ys, xs, frac=min(max(frac, 0.2), 0.8), return_sorted=True)
        return smoothed[:, 0].astype(float).tolist(), smoothed[:, 1].astype(float).tolist()
    except (ValueError, np.linalg.LinAlgError):
        slope, intercept = np.polyfit(xs, ys, 1)
        grid = np.linspace(float(xs.min()), float(xs.max()), min(40, len(xs)))
        return grid.astype(float).tolist(), (intercept + slope * grid).astype(float).tolist()


def partial_residuals_from_frames(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    processed_data: pd.DataFrame,
    variable: str,
) -> pd.DataFrame:
    """Frame-based partial residuals used by the Dash comparison callback.

    The returned frame keeps the historical columns: the output rows, the
    chosen variable, and ``partial_residual = residual + coefficient * x``.
    An empty frame is returned when the variable or its coefficient is missing.
    """
    if variable not in processed_data.columns:
        return pd.DataFrame()

    if coefficients is not None and len(coefficients) > 0:
        if "term" in coefficients.columns and "variable" not in coefficients.columns:
            coefficients = coefficients.rename(columns={"term": "variable"})
        if "estimate" in coefficients.columns and "coefficient" not in coefficients.columns:
            coefficients = coefficients.rename(columns={"estimate": "coefficient"})

    if "variable" not in coefficients.columns or "coefficient" not in coefficients.columns:
        return pd.DataFrame()

    if variable not in coefficients["variable"].values:
        return pd.DataFrame()

    coef = coefficients[coefficients["variable"] == variable]["coefficient"].values
    if len(coef) == 0:
        return pd.DataFrame()
    coef = coef[0]

    var_values = processed_data[variable].dropna()
    if len(var_values) > 0:
        var_mean = abs(var_values.mean())
        if var_mean > 100 and abs(coef) < 10:
            warnings.warn(
                "Potential scale mismatch detected for variable '{0}'. "
                "Variable values have mean={1:.1f}, but coefficient={2:.4f}. "
                "If your model uses normalized features (e.g., StepNormalize), "
                "pass BAKED data (after recipe preprocessing) instead of raw data "
                "to get meaningful partial residual plots.".format(variable, var_mean, coef),
                UserWarning,
            )

    result = outputs.copy()
    if "date" in processed_data.columns and "date" in result.columns:
        var_data = processed_data[["date", variable]].copy()
        result = result.merge(var_data, on="date", how="left")
    else:
        result[variable] = processed_data[variable].values[: len(result)]

    result["partial_residual"] = result["residuals"] + coef * result[variable]
    return result


def _model_fit(fit):
    inner = getattr(fit, "fit", None)
    if inner is not None and hasattr(inner, "fit_data") and hasattr(inner, "blueprint"):
        return inner
    if hasattr(fit, "fit_data") and hasattr(fit, "blueprint"):
        return fit
    raise TypeError("partial_residuals expected a WorkflowFit or ModelFit.")


def _model_type(fit) -> str:
    model_fit = _model_fit(fit) if hasattr(fit, "fit") or hasattr(fit, "spec") else None
    spec = getattr(fit, "spec", None)
    if spec is None and model_fit is not None:
        spec = getattr(model_fit, "spec", None)
    model_type = getattr(spec, "model_type", None)
    return str(model_type or "this model")


def _no_terms_message(model_type: str) -> str:
    return (
        "{0} has no additive coefficient terms. Partial residuals need a linear "
        "term b*x. Use feature importance or the prediction profiler instead."
    ).format(model_type)


def _has_additive_estimator(model_fit) -> bool:
    estimator = (getattr(model_fit, "fit_data", None) or {}).get("model")
    if estimator is None:
        return False
    coef = getattr(estimator, "coef_", None)
    if coef is not None:
        array = np.asarray(coef)
        return array.size > 0 and array.ndim <= 2
    params = getattr(estimator, "params", None)
    if params is None:
        return False
    try:
        return len(params) > 0
    except TypeError:
        return False


def _prepare(fit, data: pd.DataFrame) -> pd.DataFrame:
    pre = getattr(fit, "pre", None)
    if pre is not None and not isinstance(pre, str) and hasattr(pre, "bake"):
        baked = pre.bake(data)
        if isinstance(baked, pd.DataFrame) and not baked.empty:
            return baked
    return data


def _design_matrix(model_fit, prepared: pd.DataFrame, original: pd.DataFrame):
    molded = forge(prepared, model_fit.blueprint, outcomes=True)
    design = molded.predictors
    outcome = None
    if molded.outcomes is not None and len(molded.outcomes.columns) > 0:
        outcome = molded.outcomes.iloc[:, 0]
    if outcome is None or len(outcome) != len(design):
        name = _outcome_name(model_fit, prepared, original)
        source = prepared if name in prepared.columns else original
        outcome = source[name]
        if len(outcome) != len(design):
            outcome = outcome.iloc[-len(design) :]
        outcome = pd.Series(np.asarray(outcome, dtype=float), index=design.index)
    return design, outcome.reset_index(drop=True)


def _outcome_name(model_fit, prepared: pd.DataFrame, original: pd.DataFrame) -> str:
    blueprint = model_fit.blueprint
    roles = getattr(blueprint, "roles", None) or {}
    outcome_names = roles.get("outcome") or []
    if outcome_names:
        return outcome_names[0]
    formula = getattr(blueprint, "formula", None)
    if isinstance(formula, str) and "~" in formula:
        return formula.split("~", 1)[0].strip()
    for frame in (prepared, original):
        for column in frame.columns:
            if column in ("sales", "y", "outcome"):
                return column
    raise ValueError("Could not identify the outcome column for partial residuals.")


def _coefficient_map(model_fit) -> dict:
    _outputs, coefficients, _stats = model_fit.extract_outputs()
    if coefficients is None or len(coefficients) == 0:
        return {}
    frame = coefficients
    if "variable" not in frame.columns and "term" in frame.columns:
        frame = frame.rename(columns={"term": "variable"})
    if "coefficient" not in frame.columns and "estimate" in frame.columns:
        frame = frame.rename(columns={"estimate": "coefficient"})
    if "variable" not in frame.columns or "coefficient" not in frame.columns:
        return {}
    mapping = {}
    for _index, row in frame.iterrows():
        name = row["variable"]
        if name in INTERCEPT_NAMES or pd.isna(name):
            continue
        value = row["coefficient"]
        if pd.isna(value):
            continue
        key = str(name)
        if key not in mapping:
            mapping[key] = float(value)
    return mapping


def _aligned_prediction(model_fit, design: pd.DataFrame) -> np.ndarray:
    estimator = model_fit.fit_data["model"]
    predictors = design.drop(
        columns=[column for column in design.columns if column in INTERCEPT_NAMES],
        errors="ignore",
    )
    trained = model_fit.fit_data.get("X_train")
    if isinstance(trained, pd.DataFrame) and len(trained.columns) > 0:
        missing = [column for column in trained.columns if column not in predictors.columns]
        if missing:
            raise ValueError(
                "Design matrix is missing trained columns: {0}.".format(
                    ", ".join(str(c) for c in missing)
                )
            )
        predictors = predictors[list(trained.columns)]
    predicted = np.asarray(estimator.predict(predictors), dtype=float).reshape(-1)
    return predicted
