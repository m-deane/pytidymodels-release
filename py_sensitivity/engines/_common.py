"""
Shared helpers for sensitivity engines.

Extracted from the PFI engine so they can be reused by PDP, ICE, ALE,
scenario, and Morris engines without duplication.
"""

from typing import Any, List, Optional, Sequence
import numpy as np
import pandas as pd

from py_sensitivity.exceptions import MissingHistoryBufferError, SensitivityError
from py_sensitivity.preprocess import PreprocessBridge


def extract_estimator(fit: Any) -> Any:
    """
    Pull the underlying sklearn-compatible estimator out of a fit.

    Tries ``fit.fit_data['model']`` first (the standard parsnip convention),
    then ``fit.fit_data['estimator']`` for engines that use that key.
    """
    model_fit = getattr(fit, "fit", fit)
    fit_data = getattr(model_fit, "fit_data", None) or {}

    estimator = fit_data.get("model") or fit_data.get("estimator")
    if estimator is None:
        raise SensitivityError(
            "Cannot locate underlying estimator for sensitivity engine. "
            "Expected fit_data['model'] or fit_data['estimator']."
        )
    return estimator


def estimator_feature_columns(fit: Any, estimator: Any) -> Optional[list]:
    """
    Determine the exact set of feature columns the estimator saw at fit time.

    Order of attempts:
    1. ``estimator.feature_names_in_`` (sklearn 1.0+ standard).
    2. ``model_fit.fit_data['X_train'].columns`` (parsnip convention).
    3. ``model_fit.blueprint.column_order`` minus ``Intercept`` (formula path).
    """
    fnames = getattr(estimator, "feature_names_in_", None)
    if fnames is not None:
        return [str(c) for c in fnames]

    model_fit = getattr(fit, "fit", fit)
    fit_data = getattr(model_fit, "fit_data", None) or {}

    X_train = fit_data.get("X_train")
    if X_train is not None and hasattr(X_train, "columns"):
        return list(X_train.columns)

    blueprint = getattr(model_fit, "blueprint", None)
    if blueprint is not None:
        column_order = getattr(blueprint, "column_order", None)
        if column_order is not None:
            return [c for c in column_order if c != "Intercept"]

    return None


def build_feature_matrix(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
) -> tuple:
    """
    Bake ``data`` and reduce it to the exact feature matrix the estimator was
    fit on.

    Returns ``(X, y, valid_mask)`` where:
      - ``X`` is the baked feature matrix restricted to fit columns
      - ``y`` is the outcome aligned to the baked frame (taken from the
        baked frame itself, since recipes may drop rows from ``data``)
      - ``valid_mask`` is the boolean mask over ``X``'s rows that survived
        NaN dropping (its index aligns with ``X``)
    """
    estimator = extract_estimator(fit)
    baked = bridge.bake(data)

    fit_columns = estimator_feature_columns(fit, estimator)
    if fit_columns is not None:
        baked, missing = _prepare_design(baked, fit_columns)
        if missing:
            raise SensitivityError(
                f"Baked evaluation data is missing columns the estimator " f"was fit on: {missing}"
            )
        X = baked[list(fit_columns)].copy()
    else:
        drop_cols = [target, "Intercept"]
        X = baked.drop(columns=[c for c in drop_cols if c in baked.columns])

    # Pull the outcome from the baked frame so the row count aligns. If the
    # recipe stripped the outcome (e.g. step_rm) we fall back to data and
    # restrict to the baked frame's index.
    if target in baked.columns:
        y_series = baked[target]
    elif target in data.columns:
        # Bake may drop rows; reindex the original outcome to the baked rows
        try:
            y_series = data.loc[baked.index, target]
        except KeyError:
            y_series = data[target].iloc[: len(baked)]
    else:
        y_series = None

    # Drop NaN rows from both X and y (NaN comes from lag steps near series start)
    valid_mask = ~X.isna().any(axis=1)
    if y_series is not None:
        valid_mask &= ~y_series.isna().to_numpy()

    X = X.loc[valid_mask].reset_index(drop=True)

    if y_series is not None:
        y = y_series.loc[valid_mask].to_numpy()
    else:
        y = None

    return X, y, valid_mask


def predict_from_fit(fit: Any, bridge: PreprocessBridge, data: pd.DataFrame) -> np.ndarray:
    """
    Predict using the workflow if available, falling back to the bare
    ModelFit. Returns a 1-D numpy array of predictions.

    For workflows whose recipe contains history-dependent steps (lag /
    rolling / diff / ewm / expanding / pct_change), we bake via
    ``bridge.bake_with_history`` — which prepends the stored history buffer
    before baking — and call the estimator directly. Using
    ``WorkflowFit.predict(data)`` in that case would re-bake the slice
    without history, producing leading NaN rows for every raw-strategy
    perturbation and silently corrupting results.
    """
    # Raw-path TS: bake with history and call the estimator directly so the
    # perturbed slice doesn't lose its leading rows to lag NaNs.
    if hasattr(fit, "pre") and bridge.required_history() > 0:
        try:
            baked = bridge.bake_with_history(data)
        except MissingHistoryBufferError:
            # A buffer the caller passed explicitly but that is too short is
            # a usage error; surface it instead of silently baking without it.
            if bridge._explicit_history_buffer is not None:
                raise
            baked = bridge.bake(data)
        except Exception:
            # If history is genuinely unavailable, fall back to the ordinary
            # predict path and let the caller surface the resulting NaNs.
            baked = bridge.bake(data)

        estimator = extract_estimator(fit)
        fit_cols = estimator_feature_columns(fit, estimator)
        if fit_cols is not None:
            baked, missing = _prepare_design(baked, fit_cols)
            if missing:
                raise SensitivityError(
                    f"Baked data is missing columns the estimator was fit " f"on: {missing}"
                )
            X = baked[list(fit_cols)]
        else:
            X = baked.drop(columns=["Intercept"], errors="ignore")
        return np.asarray(estimator.predict(X)).ravel()

    if hasattr(fit, "predict") and hasattr(fit, "pre"):
        preds_df = fit.predict(data)
    elif hasattr(fit, "predict"):
        baked = bridge.bake(data)
        preds_df = fit.predict(baked)
    else:
        raise SensitivityError("Cannot extract predictions from fit object")

    if isinstance(preds_df, pd.DataFrame):
        if ".pred" in preds_df.columns:
            return preds_df[".pred"].to_numpy()
        return preds_df.iloc[:, 0].to_numpy()

    return np.asarray(preds_df).ravel()


_CONST_COL_NAMES = ("const", "Intercept", "intercept")
_INTERCEPT_NAMES = frozenset(_CONST_COL_NAMES)


def _prepare_design(frame: pd.DataFrame, columns: Sequence[str]) -> tuple:
    """Add a column of ones for a missing intercept and list any other gaps.

    A bare ``ModelFit`` is trained on an ``Intercept`` column that ``mold``
    built and that the caller's frame does not have. Synthesizing that column
    lets the estimator see the same design. A missing predictor is still
    reported so the caller can raise.
    """
    missing = [column for column in columns if column not in frame.columns]
    intercepts = [column for column in missing if column in _INTERCEPT_NAMES]
    rest = [column for column in missing if column not in _INTERCEPT_NAMES]
    if intercepts:
        frame = frame.copy()
        for name in intercepts:
            frame[name] = 1.0
    return frame, rest


def is_statsmodels_estimator(est: Any) -> bool:
    """
    Heuristically detect a statsmodels results object.

    Statsmodels ``...Results`` objects expose ``.params`` (a Series of fitted
    coefficients) but, unlike sklearn estimators, have no ``.coef_`` attribute.
    This is the same pattern used elsewhere in the codebase to branch on the
    statsmodels family.
    """
    return hasattr(est, "params") and not hasattr(est, "coef_")


def _has_const_column(X: pd.DataFrame) -> bool:
    """True if the design matrix already carries an intercept/const column."""
    if not hasattr(X, "columns"):
        return False
    return any(c in X.columns for c in _CONST_COL_NAMES)


def adapted_predict(est: Any, X: Any) -> np.ndarray:
    """
    Predict with an sklearn- or statsmodels-fitted estimator.

    sklearn estimators are called directly. For statsmodels results objects the
    design matrix may need a constant column: statsmodels' ``OLS`` (and friends)
    are fit on an explicit intercept column, so ``len(est.params)`` equals the
    number of design columns. If the supplied ``X`` is one column short of the
    parameter count and does not already contain a ``const``/``Intercept``
    column, we add one via ``statsmodels.api.add_constant`` before predicting.

    Returns a 1-D ``np.ndarray`` regardless of the underlying estimator's
    return type.
    """
    if is_statsmodels_estimator(est):
        X_adj = X
        n_params = None
        params = getattr(est, "params", None)
        if params is not None:
            try:
                n_params = len(params)
            except TypeError:  # pragma: no cover - scalar params
                n_params = None

        n_cols = X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else None

        # Add an intercept only when the estimator was fit with one and the
        # supplied design lacks it. Be defensive: only act when we can compare
        # the param count to the column count and the design has no const yet.
        if (
            n_params is not None
            and n_cols is not None
            and n_params == n_cols + 1
            and not _has_const_column(X)
        ):
            import statsmodels.api as sm

            X_adj = sm.add_constant(X, has_constant="add")

        preds = est.predict(X_adj)
        return np.asarray(getattr(preds, "values", preds)).ravel()

    preds = est.predict(X)
    return np.asarray(getattr(preds, "values", preds)).ravel()


def _is_classifier(est: Any) -> bool:
    """
    Return True when ``est`` is a classifier.

    Uses the estimator's declared type first (``_estimator_type`` and sklearn's
    :func:`~sklearn.base.is_classifier`, which CatBoost, XGBoost and LightGBM
    wrappers honour), then a non-empty ``classes_`` attribute. A bare
    ``hasattr(est, "classes_")`` is wrong: ``CatBoostRegressor`` exposes
    ``classes_ == []``, which made PFI score a regressor by accuracy and fail
    with "continuous is not supported".
    """
    declared = getattr(est, "_estimator_type", None)
    if isinstance(declared, str):
        return declared == "classifier"
    try:
        from sklearn.base import is_classifier

        if is_classifier(est):
            return True
    except Exception:  # non-sklearn objects (statsmodels results) may not support tags
        pass
    classes = getattr(est, "classes_", None)
    if classes is None:
        return False
    try:
        return len(classes) > 0
    except TypeError:
        return False


def adapted_score(est: Any, X: Any, y: Any) -> float:
    """
    Higher-is-better score that works for sklearn and statsmodels estimators.

    Regressors are scored by R^2 computed from predictions (statsmodels results
    objects have no ``.score``; :func:`adapted_predict` handles the constant
    alignment). Classifiers, detected by :func:`_is_classifier` (declared
    estimator type, else a non-empty ``classes_``) or a non-numeric outcome,
    are scored by accuracy, since R^2 is undefined for class labels.
    """
    from sklearn.metrics import accuracy_score, r2_score

    y_pred = adapted_predict(est, X)
    y_true = np.asarray(getattr(y, "values", y)).ravel()
    if _is_classifier(est) or not np.issubdtype(y_true.dtype, np.number):
        return float(accuracy_score(y_true, y_pred))
    return float(r2_score(y_true, y_pred))


def model_label(fit: Any) -> str:
    """Return a short string identifying the model type for result frames."""
    model_fit = getattr(fit, "fit", fit)
    spec = getattr(model_fit, "spec", None)
    if spec is None:
        return ""
    return f"{getattr(spec, 'model_type', '')}_{getattr(spec, 'engine', '')}"


def quantile_grid(values: np.ndarray, grid_resolution: int) -> np.ndarray:
    """
    Build a grid of sensible evaluation points for a numeric feature.

    Uses quantile-spaced points when the feature has many unique values and
    falls back to unique values when the feature is discrete.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.asarray([])

    unique = np.unique(values)
    if len(unique) <= grid_resolution:
        return unique

    percentiles = np.linspace(0, 100, grid_resolution)
    grid = np.percentile(values, percentiles)
    return np.unique(grid)


def bin_edges_from_quantiles(values: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile-based bin edges for ALE-style partitioning."""
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return np.asarray([])

    quantiles = np.linspace(0, 100, n_bins + 1)
    edges = np.percentile(values, quantiles)
    edges = np.unique(edges)
    return edges


def rebuild_constructed(
    bridge: PreprocessBridge, data: Optional[pd.DataFrame], columns: Sequence[str]
) -> bool:
    """True when ``columns`` are raw inputs and the design rebuilds other columns.

    A baked edit of those inputs would leave ``x1:x2`` or an ``I()`` term at
    its observed values. Callers then predict through the preprocessor.
    """
    if data is None or not bridge.has_constructed_columns():
        return False
    return all(column in data.columns for column in columns)


def mean_prediction_at(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    estimator: Any,
    X: pd.DataFrame,
    assignment: dict,
    rebuild: bool,
) -> float:
    """Mean prediction after setting each name in ``assignment`` to a scalar.

    ``rebuild=True`` writes the assignment onto a copy of the raw frame and
    predicts through the preprocessor, so a formula interaction or an ``I()``
    term is recomputed. Otherwise the assignment is written onto a copy of
    the design matrix.
    """
    if rebuild:
        frame = data.copy()
        for name, value in assignment.items():
            frame[name] = value
        return float(np.mean(predict_from_fit(fit, bridge, frame)))
    frame = X.copy()
    for name, value in assignment.items():
        frame[name] = value
    return float(np.mean(adapted_predict(estimator, frame)))


def sklearn_supports_custom_grid() -> bool:
    """True when ``sklearn.inspection.partial_dependence`` takes ``custom_values``."""
    import inspect

    from sklearn.inspection import partial_dependence

    return "custom_values" in inspect.signature(partial_dependence).parameters
