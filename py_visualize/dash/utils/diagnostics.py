"""Diagnostic utilities for residual analysis and traffic lights."""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Tuple, Any
from scipy import stats


def calculate_durbin_watson(residuals: np.ndarray) -> float:
    """
    Calculate Durbin-Watson statistic for autocorrelation.

    Parameters
    ----------
    residuals : np.ndarray
        Model residuals

    Returns
    -------
    float
        Durbin-Watson statistic (0 to 4, 2 is no autocorrelation)
    """
    residuals = np.array(residuals, dtype=float)
    residuals = residuals[~np.isnan(residuals)]

    if len(residuals) < 2:
        return np.nan

    diff_resid = np.diff(residuals)
    dw = np.sum(diff_resid**2) / np.sum(residuals**2)

    return dw


def calculate_shapiro_wilk(residuals: np.ndarray) -> Tuple[float, float]:
    """
    Calculate Shapiro-Wilk test for normality.

    Parameters
    ----------
    residuals : np.ndarray
        Model residuals

    Returns
    -------
    tuple
        (statistic, p-value)
    """
    residuals = np.array(residuals, dtype=float)
    residuals = residuals[~np.isnan(residuals)]

    if len(residuals) < 3:
        return (np.nan, np.nan)

    # Shapiro-Wilk has sample size limits
    if len(residuals) > 5000:
        # Sample for large datasets
        residuals = np.random.choice(residuals, 5000, replace=False)

    try:
        stat, p_value = stats.shapiro(residuals)
        return (stat, p_value)
    except Exception:
        return (np.nan, np.nan)


def calculate_ljung_box(residuals: np.ndarray, lags: int = 10) -> Tuple[float, float]:
    """
    Calculate Ljung-Box test for autocorrelation.

    Parameters
    ----------
    residuals : np.ndarray
        Model residuals
    lags : int
        Number of lags to test

    Returns
    -------
    tuple
        (statistic, p-value)
    """
    residuals = np.array(residuals, dtype=float)
    residuals = residuals[~np.isnan(residuals)]

    if len(residuals) < lags + 1:
        return (np.nan, np.nan)

    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox

        result = acorr_ljungbox(residuals, lags=[lags], return_df=True)
        return (result["lb_stat"].values[0], result["lb_pvalue"].values[0])
    except Exception:
        return (np.nan, np.nan)


def calculate_breusch_pagan(
    residuals: np.ndarray,
    fitted: np.ndarray,
) -> Tuple[float, float]:
    """
    Calculate Breusch-Pagan test for heteroscedasticity.

    Parameters
    ----------
    residuals : np.ndarray
        Model residuals
    fitted : np.ndarray
        Fitted values

    Returns
    -------
    tuple
        (statistic, p-value)
    """
    residuals = np.array(residuals, dtype=float)
    fitted = np.array(fitted, dtype=float)

    mask = ~(np.isnan(residuals) | np.isnan(fitted))
    residuals = residuals[mask]
    fitted = fitted[mask]

    if len(residuals) < 3:
        return (np.nan, np.nan)

    try:
        from statsmodels.stats.diagnostic import het_breuschpagan
        import statsmodels.api as sm

        X = sm.add_constant(fitted)
        lm, lm_pvalue, fvalue, f_pvalue = het_breuschpagan(residuals, X)
        return (lm, lm_pvalue)
    except Exception:
        return (np.nan, np.nan)


def get_traffic_light_color(
    value: float,
    metric_type: str,
) -> str:
    """
    Determine traffic light color based on metric value.

    Parameters
    ----------
    value : float
        Metric value
    metric_type : str
        Type of metric: 'durbin_watson', 'vif', 'normality_pvalue', 'p_value'

    Returns
    -------
    str
        Color: 'green', 'yellow', 'red'
    """
    if pd.isna(value):
        return "gray"

    if metric_type == "durbin_watson":
        # Ideal is 2, range 0-4
        if 1.5 <= value <= 2.5:
            return "green"
        elif 1.0 <= value < 1.5 or 2.5 < value <= 3.0:
            return "yellow"
        else:
            return "red"

    elif metric_type == "vif":
        # Lower is better
        if value < 5:
            return "green"
        elif value < 10:
            return "yellow"
        else:
            return "red"

    elif metric_type == "normality_pvalue":
        # Higher p-value means more normal
        if value > 0.05:
            return "green"
        elif value > 0.01:
            return "yellow"
        else:
            return "red"

    elif metric_type == "p_value":
        # Lower is better for significance
        if value < 0.05:
            return "green"
        elif value < 0.10:
            return "yellow"
        else:
            return "red"

    elif metric_type == "ljung_box_pvalue":
        # Higher p-value means no autocorrelation
        if value > 0.05:
            return "green"
        elif value > 0.01:
            return "yellow"
        else:
            return "red"

    else:
        return "gray"


def calculate_traffic_lights(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
    model: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Calculate all traffic light indicators for a model.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs with residuals
    coefficients : pd.DataFrame
        Model coefficients with VIF and p-values
    model : str, optional
        Filter by specific model

    Returns
    -------
    dict
        Dictionary with metric names as keys, containing value and color
    """
    result = {
        "autocorrelation": {"value": np.nan, "color": "gray", "label": "Autocorrelation"},
        "multicollinearity": {"value": np.nan, "color": "gray", "label": "Multicollinearity"},
        "normality": {"value": np.nan, "color": "gray", "label": "Normality"},
        "p_values": {"value": np.nan, "color": "gray", "label": "P Values"},
        "max_p_value": {"value": np.nan, "color": "gray", "label": "Max P Value"},
    }

    # Filter by model if specified
    if model is not None:
        if "model" in outputs.columns:
            outputs = outputs[outputs["model"] == model]
        if "model" in coefficients.columns:
            coefficients = coefficients[coefficients["model"] == model]

    # Get residuals (train only for diagnostics)
    if "split" in outputs.columns:
        train_outputs = outputs[outputs["split"] == "train"]
    else:
        train_outputs = outputs

    if "residuals" in train_outputs.columns and len(train_outputs) > 0:
        residuals = train_outputs["residuals"].dropna().values

        # Durbin-Watson for autocorrelation
        dw = calculate_durbin_watson(residuals)
        result["autocorrelation"]["value"] = round(dw, 2) if not np.isnan(dw) else np.nan
        result["autocorrelation"]["color"] = get_traffic_light_color(dw, "durbin_watson")

        # Shapiro-Wilk for normality
        _, sw_pvalue = calculate_shapiro_wilk(residuals)
        result["normality"]["value"] = round(sw_pvalue, 4) if not np.isnan(sw_pvalue) else np.nan
        result["normality"]["color"] = get_traffic_light_color(sw_pvalue, "normality_pvalue")

    # VIF for multicollinearity
    if "vif" in coefficients.columns and len(coefficients) > 0:
        max_vif = coefficients["vif"].max()
        result["multicollinearity"]["value"] = (
            round(max_vif, 2) if not np.isnan(max_vif) else np.nan
        )
        result["multicollinearity"]["color"] = get_traffic_light_color(max_vif, "vif")

    # P-values
    if "p_value" in coefficients.columns and len(coefficients) > 0:
        max_p = coefficients["p_value"].max()
        result["max_p_value"]["value"] = round(max_p, 4) if not np.isnan(max_p) else np.nan
        result["max_p_value"]["color"] = get_traffic_light_color(max_p, "p_value")

        # P-values overall (are all significant?)
        all_significant = (coefficients["p_value"] < 0.05).all()
        mostly_significant = (coefficients["p_value"] < 0.10).mean() > 0.8
        if all_significant:
            result["p_values"]["color"] = "green"
            result["p_values"]["value"] = "All < 0.05"
        elif mostly_significant:
            result["p_values"]["color"] = "yellow"
            result["p_values"]["value"] = "Some > 0.05"
        else:
            result["p_values"]["color"] = "red"
            result["p_values"]["value"] = "Many > 0.05"

    return result


def calculate_traffic_lights_for_models(
    outputs: pd.DataFrame,
    coefficients: pd.DataFrame,
) -> pd.DataFrame:
    """
    Calculate traffic lights for all models.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs
    coefficients : pd.DataFrame
        Model coefficients

    Returns
    -------
    pd.DataFrame
        DataFrame with model and traffic light columns
    """
    if "model" not in outputs.columns:
        return pd.DataFrame()

    models = outputs["model"].unique()
    results = []

    for model in models:
        lights = calculate_traffic_lights(outputs, coefficients, model)
        row = {"model": model}
        for key, value in lights.items():
            row[f"{key}_value"] = value["value"]
            row[f"{key}_color"] = value["color"]
        results.append(row)

    return pd.DataFrame(results)
