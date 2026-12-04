"""
Hybrid TS-SHAP: genuine per-component attribution for hybrid time-series models.

Hybrid models (arima_boost, prophet_boost, ...) decompose a forecast into

    prediction = trend_component + booster_component

where the trend is a statistical TS model (SARIMAX / Prophet) fitted on the
level and the booster (XGBoost) is fitted on the trend's *residuals*. A naive
SHAP run only sees one of the two sub-models and silently mislabels the result.

This module attributes on **each component on its own terms** rather than
faking a single unified SHAP:

* **Booster component** — the XGBoost residual model is genuinely tree-SHAP
  explainable. We reconstruct the booster's *actual* training feature matrix
  (the same exogenous / time features the engine fit on) and run real
  ``shap.TreeExplainer`` (``approximate=False``). These are true per-feature
  Shapley values, flagged ``attribution_path="booster_tree_shap"``.

* **Trend component** — handled per trend type:
    - **SARIMAX with exogenous regressors**: the fitted state-space model
      exposes its exogenous regression coefficients in ``model.params``. We
      attribute the exog-driven part of the trend as
      ``coef_k * (x_k - mean(x_k))`` — a real, signed, additive decomposition
      of the linear exogenous effect (not a magnitude proxy). Flagged
      ``attribution_path="trend_arima_coef"``.
    - **SARIMAX without exogenous regressors, or Prophet**: there is no honest
      per-feature attribution of the trend (Prophet decomposes into
      trend/seasonality, not into the modelling features; an exog-free ARIMA
      has no feature to attribute to). We report the trend as a single
      undecomposed component with the value the engine actually produced and
      flag it ``explainability_flag="undecomposable_trend"`` — we never
      fabricate per-feature numbers for it.

Backward compatibility: every column the previous implementation returned
(``observation_id``, ``variable``, ``shap_value``, ``abs_shap``, ``component``,
``trend_contribution``, ``booster_contribution``, ``prediction``,
``base_value``, ``feature_value``) is preserved. Two honesty columns are added:
``attribution_path`` and ``explainability_flag``.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

# Trend-model fitted-value keys, paired with the model-object key they belong to.
_TREND_FITTED_KEYS = ("arima_fitted", "prophet_fitted", "model1_fitted")
_TREND_MODEL_KEYS = ("arima_model", "prophet_model", "model1_fit")
# Intercept-style names that are never genuine exogenous predictors.
_INTERCEPT_NAMES = {"const", "Intercept", "intercept"}


def _fit_data_of(fit: Any) -> Optional[Dict]:
    """``fit_data`` of a ModelFit, or of the ModelFit a WorkflowFit wraps (else None)."""
    fit_data = getattr(fit, "fit_data", None)
    if fit_data is None:
        # WorkflowFit keeps its parsnip ModelFit in the ``fit`` field.
        fit_data = getattr(getattr(fit, "fit", None), "fit_data", None)
    return fit_data if isinstance(fit_data, dict) else None


def is_hybrid_fit(fit: Any) -> bool:
    """Check if a fit is from a hybrid engine with decomposable components.

    Accepts a ModelFit or a WorkflowFit wrapping one.
    """
    fit_data = _fit_data_of(fit)
    if fit_data is None:
        return False
    has_xgb = "xgb_model" in fit_data
    has_trend = any(k in fit_data for k in _TREND_MODEL_KEYS)
    return has_xgb and has_trend


def explain_hybrid(
    fit: Any,
    data: Optional[pd.DataFrame] = None,
    background_size: int = 100,
) -> pd.DataFrame:
    """Compute genuine per-component attribution for a hybrid TS model.

    The booster component is explained with real tree SHAP; the trend
    component is attributed on its own terms (real ARIMA exog coefficients
    where available, otherwise flagged honestly as undecomposable).

    Parameters
    ----------
    fit:
        ModelFit from a hybrid engine (arima_boost, prophet_boost, ...), or a
        WorkflowFit wrapping one (same result as ``fit.extract_fit_parsnip()``).
    data:
        ``None`` attributes the training matrix reconstructed from the fit.
        A DataFrame is accepted when it has the same row count and every
        shared column matches that matrix, which is how ``fit.explain`` passes
        the training frame. Any other frame raises ``ValueError``: the
        attributions would still be the training rows.
    background_size:
        Number of background samples for SHAP explainers.

    Returns
    -------
    DataFrame with one row per (observation, variable) for the booster, plus
    one row per (observation, trend-variable) for genuinely-decomposable trend
    components (ARIMA exog), or one summary row per observation for an
    undecomposable trend. Columns:
        observation_id, variable, shap_value, abs_shap, component,
        trend_contribution, booster_contribution, prediction, base_value,
        feature_value, attribution_path, explainability_flag
    """
    try:
        import shap  # noqa: F401  (import validated; used in helpers)
    except ImportError:
        raise ImportError("SHAP package not installed. Install with: pip install shap>=0.43.0")

    fit_data = _fit_data_of(fit)
    if fit_data is None:
        raise TypeError(
            f"explain_hybrid() requires a ModelFit or WorkflowFit from a hybrid engine "
            f"(arima_boost, prophet_boost, ...); received {type(fit).__name__}, which has "
            f"no fit_data.  For a NestedWorkflowFit, pass one group's fit."
        )
    xgb_model = fit_data.get("xgb_model")
    if xgb_model is None:
        raise ValueError("No xgb_model found in fit_data — not a hybrid booster fit.")

    trend_fitted = _get_trend_fitted(fit_data)
    xgb_fitted = _as_1d(fit_data.get("xgb_fitted"))

    # Reconstruct the booster's genuine training feature matrix.
    X_booster, booster_feature_source = _reconstruct_booster_features(fit_data, xgb_model)
    if X_booster is None:
        raise ValueError(
            "Cannot reconstruct the booster's feature matrix from fit_data. "
            "Hybrid SHAP needs the exogenous/time features the booster was fit on "
            "(exog_vars / exog_cols + _baked_training_data, or an explicit "
            "X_boost_train)."
        )

    n_obs = len(X_booster)
    _require_training_rows(data, X_booster)

    # --- Booster component: real tree SHAP ---------------------------------
    booster_shap, booster_base = _explain_booster_tree_shap(xgb_model, X_booster, background_size)
    feature_names = list(X_booster.columns)

    # --- Trend component: attribute on its own terms -----------------------
    trend_type, trend_model = _get_trend_model(fit_data)
    trend_attr = _explain_trend(
        trend_type=trend_type,
        trend_model=trend_model,
        fit_data=fit_data,
        X_booster=X_booster,
        n_obs=n_obs,
    )

    rows: List[Dict[str, Any]] = []
    for i in range(n_obs):
        trend_val = (
            float(trend_fitted[i]) if trend_fitted is not None and i < len(trend_fitted) else np.nan
        )
        boost_val = (
            float(xgb_fitted[i]) if xgb_fitted is not None and i < len(xgb_fitted) else np.nan
        )
        pred = (
            trend_val + boost_val if not np.isnan(trend_val) and not np.isnan(boost_val) else np.nan
        )

        # Booster rows: genuine tree SHAP per feature.
        for j, feat in enumerate(feature_names):
            fv = X_booster.iloc[i, j]
            rows.append(
                {
                    "observation_id": i,
                    "variable": feat,
                    "shap_value": float(booster_shap[i, j]),
                    "abs_shap": float(abs(booster_shap[i, j])),
                    "component": "booster",
                    "trend_contribution": trend_val,
                    "booster_contribution": boost_val,
                    "prediction": pred,
                    "base_value": booster_base,
                    "feature_value": float(fv) if not pd.isna(fv) else np.nan,
                    "attribution_path": "booster_tree_shap",
                    "explainability_flag": None,
                }
            )

        # Trend rows: genuine ARIMA-exog attribution, or one honest summary row.
        for trend_row in trend_attr.rows_for_obs(i, X_booster):
            trend_row.update(
                {
                    "observation_id": i,
                    "component": "trend",
                    "trend_contribution": trend_val,
                    "booster_contribution": boost_val,
                    "prediction": pred,
                }
            )
            rows.append(trend_row)

    df = pd.DataFrame(rows)
    df.attrs["row_source"] = "training_matrix"
    df.attrs["booster_feature_source"] = booster_feature_source
    df.attrs["trend_attribution_path"] = trend_attr.attribution_path
    df.attrs["trend_explainability_flag"] = trend_attr.explainability_flag
    return df


# ---------------------------------------------------------------------------
# Booster attribution (genuine tree SHAP)
# ---------------------------------------------------------------------------


def _require_training_rows(data: Optional[pd.DataFrame], X_booster: pd.DataFrame) -> None:
    """Reject a frame that is not the booster training matrix.

    ``explain_hybrid`` always attributes that matrix. Returning it for a
    different ``data`` argument would label training attributions as an
    explanation of those other rows.
    """
    if data is None:
        return
    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "explain_hybrid data must be a DataFrame or None, got {0}.".format(type(data).__name__)
        )
    if len(data) != len(X_booster):
        raise ValueError(
            "explain_hybrid attributes the booster training matrix "
            "({0} rows). The data argument has {1} rows. Pass the training "
            "frame, or omit data.".format(len(X_booster), len(data))
        )
    shared = [column for column in X_booster.columns if column in data.columns]
    for column in shared:
        left = pd.to_numeric(X_booster[column], errors="coerce").to_numpy(dtype=float)
        right = pd.to_numeric(data[column], errors="coerce").to_numpy(dtype=float)
        if left.shape != right.shape or not np.allclose(
            left, right, equal_nan=True, rtol=1e-5, atol=1e-8
        ):
            raise ValueError(
                "explain_hybrid attributes the booster training matrix. "
                "Column {0!r} in data does not match that matrix. Pass the "
                "training frame, or omit data.".format(column)
            )


def _explain_booster_tree_shap(
    xgb_model: Any, X_booster: pd.DataFrame, background_size: int
) -> Tuple[np.ndarray, float]:
    """Real tree SHAP for the XGBoost residual booster.

    Returns a 2D (n_obs, n_features) SHAP array and the scalar base value.
    Falls back to KernelExplainer only if TreeExplainer cannot load the model
    (e.g. a non-tree mock); the kernel path is still genuine SHAP, never a
    proxy.
    """
    import shap

    n_obs = len(X_booster)
    bg_size = min(background_size, n_obs)
    rng = np.random.default_rng(42)
    bg_idx = rng.choice(n_obs, bg_size, replace=False)
    X_background = X_booster.iloc[bg_idx]

    try:
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_booster, check_additivity=False)
        base_value = _scalar_base(explainer.expected_value)
    except TypeError:
        # Older SHAP / non-XGBoost tree without the check_additivity kwarg.
        explainer = shap.TreeExplainer(xgb_model)
        shap_values = explainer.shap_values(X_booster)
        base_value = _scalar_base(explainer.expected_value)
    except Exception:
        cols = list(X_booster.columns)

        def predict_fn(x):
            frame = x if isinstance(x, pd.DataFrame) else pd.DataFrame(x, columns=cols)
            return xgb_model.predict(frame)

        explainer = shap.KernelExplainer(predict_fn, X_background)
        shap_values = explainer.shap_values(X_booster)
        base_value = _scalar_base(explainer.expected_value)

    shap_arr = np.asarray(shap_values)
    if shap_arr.ndim == 3:
        shap_arr = (
            shap_arr[:, :, 0] if shap_arr.shape[2] == 1 else np.mean(np.abs(shap_arr), axis=-1)
        )
    return shap_arr, base_value


# ---------------------------------------------------------------------------
# Trend attribution (genuine where possible, honestly flagged otherwise)
# ---------------------------------------------------------------------------


class _TrendAttribution:
    """Holder for a trend component's attribution strategy and its results."""

    def __init__(
        self,
        attribution_path: str,
        explainability_flag: Optional[str],
        per_feature: Optional[Dict[str, np.ndarray]] = None,
        trend_summary: Optional[np.ndarray] = None,
    ):
        self.attribution_path = attribution_path
        self.explainability_flag = explainability_flag
        # per_feature: feature_name -> contribution array (genuine ARIMA path)
        self.per_feature = per_feature
        # trend_summary: per-observation trend value (undecomposable path)
        self.trend_summary = trend_summary

    def rows_for_obs(self, i: int, X_booster: pd.DataFrame) -> List[Dict[str, Any]]:
        """Build the trend row(s) for observation ``i``."""
        if self.per_feature is not None:
            out = []
            for feat, contrib in self.per_feature.items():
                fv = X_booster.iloc[i][feat] if feat in X_booster.columns else np.nan
                out.append(
                    {
                        "variable": f"{feat}__trend",
                        "shap_value": float(contrib[i]),
                        "abs_shap": float(abs(contrib[i])),
                        "base_value": np.nan,
                        "feature_value": float(fv) if not pd.isna(fv) else np.nan,
                        "attribution_path": self.attribution_path,
                        "explainability_flag": self.explainability_flag,
                    }
                )
            return out

        # Undecomposable trend: one honest summary row, no faked per-feature split.
        val = (
            float(self.trend_summary[i])
            if self.trend_summary is not None and i < len(self.trend_summary)
            else np.nan
        )
        return [
            {
                "variable": "__trend__",
                "shap_value": val,
                "abs_shap": float(abs(val)) if not np.isnan(val) else np.nan,
                "base_value": np.nan,
                "feature_value": np.nan,
                "attribution_path": self.attribution_path,
                "explainability_flag": self.explainability_flag,
            }
        ]


def _explain_trend(
    trend_type: Optional[str],
    trend_model: Any,
    fit_data: Dict,
    X_booster: pd.DataFrame,
    n_obs: int,
) -> _TrendAttribution:
    """Dispatch trend attribution by trend-model type."""
    trend_fitted = _get_trend_fitted(fit_data)

    if trend_type == "arima":
        attr = _explain_trend_arima(trend_model, fit_data, X_booster, n_obs)
        if attr is not None:
            return attr
        # ARIMA without usable exog regressors → undecomposable.
        return _TrendAttribution(
            attribution_path="trend_undecomposable",
            explainability_flag="undecomposable_trend",
            trend_summary=trend_fitted,
        )

    if trend_type == "prophet":
        # Prophet decomposes into trend/seasonality, not into the modelling
        # features. There is no honest per-feature attribution of the trend.
        return _TrendAttribution(
            attribution_path="trend_undecomposable",
            explainability_flag="undecomposable_trend",
            trend_summary=trend_fitted,
        )

    # Unknown / generic trend model: report honestly, do not fake a split.
    return _TrendAttribution(
        attribution_path="trend_undecomposable",
        explainability_flag="undecomposable_trend",
        trend_summary=trend_fitted,
    )


def _explain_trend_arima(
    arima_model: Any,
    fit_data: Dict,
    X_booster: pd.DataFrame,
    n_obs: int,
) -> Optional[_TrendAttribution]:
    """Genuine per-feature attribution of an ARIMA trend's exogenous effect.

    The fitted SARIMAX model exposes its exogenous regression coefficients in
    ``model.params`` (named after the exog columns). The contribution of exog
    feature ``k`` to the modelled level is, by construction of the linear exog
    term, ``beta_k * x_k``; we centre it as ``beta_k * (x_k - mean(x_k))`` so
    each feature's attribution is a signed deviation from the average level
    (the constant part folds into the undecomposed remainder). This is a real,
    additive decomposition of the *linear exogenous* component of the trend,
    not a magnitude proxy.

    Returns ``None`` when the model has no usable exog coefficients, so the
    caller can flag the trend as undecomposable instead of fabricating values.
    """
    params = getattr(arima_model, "params", None)
    if params is None or not hasattr(params, "index"):
        return None

    exog_vars = fit_data.get("exog_vars") or fit_data.get("exog_cols")
    if not exog_vars:
        return None

    per_feature: Dict[str, np.ndarray] = {}
    for feat in exog_vars:
        if feat in _INTERCEPT_NAMES:
            continue
        if feat not in params.index:
            continue
        if feat not in X_booster.columns:
            continue
        beta = float(params[feat])
        col = pd.to_numeric(X_booster[feat], errors="coerce").to_numpy(dtype=float)
        centred = col - np.nanmean(col)
        per_feature[feat] = beta * centred

    if not per_feature:
        return None

    return _TrendAttribution(
        attribution_path="trend_arima_coef",
        explainability_flag=None,
        per_feature=per_feature,
    )


# ---------------------------------------------------------------------------
# fit_data plumbing
# ---------------------------------------------------------------------------


def _get_trend_fitted(fit_data: Dict) -> Optional[np.ndarray]:
    """Extract the trend component's fitted values."""
    for key in _TREND_FITTED_KEYS:
        val = fit_data.get(key)
        if val is not None:
            return _as_1d(val)
    return None


def _get_trend_model(fit_data: Dict) -> Tuple[Optional[str], Any]:
    """Return (trend_type, trend_model_object).

    trend_type is one of "arima", "prophet", "generic", or None.
    """
    if fit_data.get("arima_model") is not None:
        return "arima", fit_data.get("arima_model")
    if fit_data.get("prophet_model") is not None:
        return "prophet", fit_data.get("prophet_model")
    if fit_data.get("model1_fit") is not None:
        return "generic", fit_data.get("model1_fit")
    return None, None


def _reconstruct_booster_features(
    fit_data: Dict, xgb_model: Any
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Reconstruct the booster's genuine training feature matrix.

    Returns (DataFrame, source_label). Tries, in order:
      1. An explicitly stored booster feature frame (X_boost_train / xgb_X_train).
      2. Reconstruction from the engine's exogenous columns (exog_vars /
         exog_cols) applied to the baked/raw training data — applying the
         engine's label encoders where present (prophet_boost categoricals).
      3. ``X_train`` filtered to the model's ``feature_names_in_``.

    The reconstructed matrix is the *same* matrix the engine fit the booster
    on, so SHAP run against it yields genuine attributions (verified by
    predict-equality in tests).
    """
    # 1. Explicit stored frame.
    for key in ("X_boost_train", "xgb_X_train"):
        stored = fit_data.get(key)
        if stored is not None:
            df = _coerce_frame(stored, xgb_model)
            if df is not None:
                return df, key

    # 2. Reconstruct from exogenous columns + training data.
    exog_vars = fit_data.get("exog_vars") or fit_data.get("exog_cols")
    train = fit_data.get("_baked_training_data")
    if train is None:
        train = fit_data.get("X_train")
    if exog_vars and isinstance(train, pd.DataFrame):
        cols = [c for c in exog_vars if c in train.columns]
        if cols and len(cols) == len(exog_vars):
            recon = train[cols].copy()
            label_encoders = fit_data.get("label_encoders") or {}
            for col in recon.columns:
                if recon[col].dtype == "object" or str(recon[col].dtype) == "category":
                    le = label_encoders.get(col)
                    if le is not None and hasattr(le, "transform"):
                        recon[col] = le.transform(recon[col].astype(str))
                    else:
                        recon[col] = pd.to_numeric(recon[col], errors="coerce")
            if _reconstruction_matches_fitted(recon, xgb_model, fit_data):
                return recon, "exog_reconstruction"

    # 3. X_train filtered to model's feature schema.
    feature_names = getattr(xgb_model, "feature_names_in_", None)
    X_train = fit_data.get("X_train")
    if feature_names is not None and isinstance(X_train, pd.DataFrame):
        available = [c for c in feature_names if c in X_train.columns]
        if len(available) == len(list(feature_names)):
            return X_train[list(feature_names)].copy(), "X_train"

    # 4. Exog-free trend models (e.g. arima_boost without regressors) fit the
    #    booster on the bare time index ``np.arange(n_obs)``. That feature is a
    #    deterministic function of the training length, so it can be exactly
    #    reconstructed — but only accept it when it provably reproduces the
    #    stored booster fitted values (predict-equality), never blindly.
    n_features_in = getattr(xgb_model, "n_features_in_", None)
    n_obs = fit_data.get("n_obs")
    if n_obs is None and isinstance(train, pd.DataFrame):
        n_obs = len(train)
    if n_features_in == 1 and isinstance(n_obs, (int, np.integer)) and n_obs > 0:
        time_index = pd.DataFrame({"time_index": np.arange(int(n_obs))})
        if _reconstruction_matches_fitted(time_index, xgb_model, fit_data):
            return time_index, "time_index_reconstruction"

    return None, None


def _reconstruction_matches_fitted(candidate: pd.DataFrame, xgb_model: Any, fit_data: Dict) -> bool:
    """Verify a reconstructed feature matrix reproduces the stored booster fit.

    Genuine attribution requires SHAP to run on the *exact* matrix the booster
    was trained on. We confirm this by re-predicting with the booster and
    comparing to the engine-stored ``xgb_fitted`` within tolerance. If
    ``xgb_fitted`` is unavailable we cannot verify, so we accept the candidate
    (the named-exog path is the established reconstruction) rather than fail.
    """
    xgb_fitted = _as_1d(fit_data.get("xgb_fitted"))
    if xgb_fitted is None:
        return True
    try:
        pred = np.asarray(xgb_model.predict(candidate), dtype=float).ravel()
    except Exception:
        try:
            pred = np.asarray(xgb_model.predict(candidate.values), dtype=float).ravel()
        except Exception:
            return False
    if pred.shape != xgb_fitted.shape:
        return False
    return bool(np.allclose(pred, xgb_fitted, atol=1e-5, rtol=1e-4))


def _coerce_frame(stored: Any, xgb_model: Any) -> Optional[pd.DataFrame]:
    """Coerce a stored feature object into a DataFrame with sensible columns."""
    if isinstance(stored, pd.DataFrame):
        return stored
    arr = np.asarray(stored)
    if arr.ndim != 2:
        return None
    feature_names = getattr(xgb_model, "feature_names_in_", None)
    if feature_names is not None and len(feature_names) == arr.shape[1]:
        return pd.DataFrame(arr, columns=list(feature_names))
    return pd.DataFrame(arr, columns=[f"f{i}" for i in range(arr.shape[1])])


# ---------------------------------------------------------------------------
# small numeric helpers
# ---------------------------------------------------------------------------


def _as_1d(val: Any) -> Optional[np.ndarray]:
    """Coerce a fitted-values container to a 1D float array, or None."""
    if val is None:
        return None
    if hasattr(val, "values"):
        val = val.values
    arr = np.asarray(val, dtype=float).ravel()
    return arr


def _scalar_base(expected_value: Any) -> float:
    """Reduce a SHAP expected_value (scalar / list / array) to one float."""
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        return float(np.mean(np.asarray(expected_value, dtype=float)))
    return float(expected_value)
