"""
Centralized engine metrics calculation for py_parsnip engines.

This module provides a single, consistent implementation of performance metrics
used by all engine extract_outputs() methods. Previously each engine had its own
copy of _calculate_metrics() with subtle inconsistencies (e.g., SMAPE division-by-zero
handling differed between engines).

All engines should use calculate_engine_metrics() instead of defining their own
_calculate_metrics() method.
"""

import warnings
from typing import Optional, Dict

import numpy as np


def calculate_engine_metrics(
    actuals: np.ndarray,
    predictions: np.ndarray,
    residuals: Optional[np.ndarray] = None,
    include_durbin_watson: bool = False,
) -> Dict[str, float]:
    """
    Calculate standard performance metrics for engine extract_outputs().

    Parameters
    ----------
    actuals : np.ndarray
        Actual/observed values.
    predictions : np.ndarray
        Predicted/fitted values.
    residuals : np.ndarray, optional
        Pre-computed residuals (actuals - predictions). If None, computed automatically.
    include_durbin_watson : bool, default False
        Whether to include the Durbin-Watson statistic for residual autocorrelation.

    Returns
    -------
    Dict[str, float]
        Dictionary with keys: rmse, mae, mape, smape, r_squared, mda,
        and optionally durbin_watson.
    """
    # Coerce to float arrays so np.isfinite works on integer/object inputs and
    # so masking below produces clean numeric arrays.
    actuals = np.asarray(actuals, dtype=float)
    predictions = np.asarray(predictions, dtype=float)

    if residuals is None:
        residuals = actuals - predictions
    else:
        residuals = np.asarray(residuals, dtype=float)

    # BUG-001 / BUG-004: drop non-finite (NaN/inf) pairs so a single bad fitted
    # value or actual no longer poisons every metric to NaN, and so inf no longer
    # leaks RuntimeWarnings. Mirrors py_yardstick masking
    # (~(isnan(truth) | isnan(estimate))) but also excludes +/-inf.
    finite_mask = np.isfinite(actuals) & np.isfinite(predictions) & np.isfinite(residuals)
    if not finite_mask.all():
        warnings.warn(
            f"metrics: dropped {int((~finite_mask).sum())} of {len(finite_mask)} rows with "
            "non-finite actual/fitted values before computing metrics.",
            UserWarning,
            stacklevel=2,
        )
        actuals = actuals[finite_mask]
        predictions = predictions[finite_mask]
        residuals = residuals[finite_mask]

    n = len(actuals)

    # If nothing finite remains, every metric is undefined.
    if n == 0:
        empty = {
            "rmse": np.nan,
            "mae": np.nan,
            "mape": np.nan,
            "smape": np.nan,
            "r_squared": np.nan,
            "mda": np.nan,
        }
        if include_durbin_watson:
            empty["durbin_watson"] = np.nan
        return empty

    # RMSE
    rmse = np.sqrt(np.mean(residuals**2))

    # MAE
    mae = np.mean(np.abs(residuals))

    # MAPE (avoid division by zero)
    mape_mask = actuals != 0
    mape = (
        np.mean(np.abs(residuals[mape_mask] / actuals[mape_mask]) * 100)
        if mape_mask.any()
        else np.nan
    )

    # SMAPE (with zero-division protection)
    denominator = np.abs(actuals) + np.abs(predictions)
    smape_mask = denominator != 0
    smape = (
        np.mean(2 * np.abs(residuals[smape_mask]) / denominator[smape_mask] * 100)
        if smape_mask.any()
        else np.nan
    )

    # R-squared
    ss_res = np.sum(residuals**2)
    ss_tot = np.sum((actuals - np.mean(actuals)) ** 2)
    # Constant actuals: ss_tot is exactly 0 or float round-off (e.g. ~1e-32 for a
    # repeated 0.3), which would otherwise yield R^2 ~ -1e28. Treat as undefined.
    ss_scale = float(np.sum(actuals**2))
    r_squared = 1 - (ss_res / ss_tot) if ss_tot > 1e-20 * max(ss_scale, 1e-300) else np.nan

    # MDA (Mean Directional Accuracy)
    if n > 1:
        actual_direction = np.diff(actuals) > 0
        pred_direction = np.diff(predictions) > 0
        mda = np.mean(actual_direction == pred_direction) * 100
    else:
        mda = np.nan

    metrics = {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "smape": smape,
        "r_squared": r_squared,
        "mda": mda,
    }

    # Durbin-Watson statistic for residual autocorrelation
    if include_durbin_watson:
        try:
            from statsmodels.stats.stattools import durbin_watson

            metrics["durbin_watson"] = durbin_watson(residuals)
        except Exception as e:
            warnings.warn(f"Durbin-Watson calculation failed: {e}", stacklevel=2)
            metrics["durbin_watson"] = np.nan

    return metrics


def calculate_residual_diagnostics(residuals: np.ndarray) -> Dict[str, float]:
    """
    Calculate residual diagnostic statistics for time series models.

    Shared implementation used by ARIMA, SARIMAX, ETS, Prophet, and other
    time series engines. Guards against division-by-zero in Durbin-Watson
    calculation.

    Parameters
    ----------
    residuals : np.ndarray
        Model residuals (actuals - fitted).

    Returns
    -------
    Dict[str, float]
        Dictionary with keys: durbin_watson, shapiro_wilk_stat, shapiro_wilk_p,
        ljung_box_stat, ljung_box_p, breusch_pagan_stat, breusch_pagan_p.
    """
    from scipy import stats as scipy_stats
    import statsmodels.stats.diagnostic as sm_diag

    results = {}
    n = len(residuals)

    # Durbin-Watson statistic (with division-by-zero guard)
    if n > 1:
        diff_resid = np.diff(residuals)
        sum_sq_resid = np.sum(residuals**2)
        if sum_sq_resid < np.finfo(float).eps:
            # Perfect fit: residuals are effectively zero.
            # DW=2.0 is the theoretical expectation for no autocorrelation.
            results["durbin_watson"] = 2.0
        else:
            results["durbin_watson"] = np.sum(diff_resid**2) / sum_sq_resid
    else:
        results["durbin_watson"] = np.nan

    # Shapiro-Wilk test for normality
    if n >= 3:
        shapiro_stat, shapiro_p = scipy_stats.shapiro(residuals)
        results["shapiro_wilk_stat"] = shapiro_stat
        results["shapiro_wilk_p"] = shapiro_p
    else:
        results["shapiro_wilk_stat"] = np.nan
        results["shapiro_wilk_p"] = np.nan

    # Ljung-Box test for autocorrelation
    try:
        # Ensure we have enough lags (at least 1, max 10 or n//5)
        n_lags = max(1, min(10, n // 5))
        lb_result = sm_diag.acorr_ljungbox(residuals, lags=n_lags)
        # Returns DataFrame with columns 'lb_stat' and 'lb_pvalue'
        results["ljung_box_stat"] = lb_result["lb_stat"].iloc[-1]
        results["ljung_box_p"] = lb_result["lb_pvalue"].iloc[-1]
    except Exception:
        results["ljung_box_stat"] = np.nan
        results["ljung_box_p"] = np.nan

    # Breusch-Pagan test not applicable for most TS models (no exog matrix)
    results["breusch_pagan_stat"] = np.nan
    results["breusch_pagan_p"] = np.nan

    return results


def calculate_classification_metrics(
    actuals: np.ndarray, predictions: np.ndarray
) -> Dict[str, float]:
    """
    Calculate classification metrics for engines that support classification mode.

    Parameters
    ----------
    actuals : np.ndarray
        Actual class labels.
    predictions : np.ndarray
        Predicted class labels.

    Returns
    -------
    Dict[str, float]
        Dictionary with keys: accuracy, precision, recall, f1_score.
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    accuracy = accuracy_score(actuals, predictions)
    precision = precision_score(actuals, predictions, average="weighted", zero_division=0)
    recall = recall_score(actuals, predictions, average="weighted", zero_division=0)
    f1 = f1_score(actuals, predictions, average="weighted", zero_division=0)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
    }
