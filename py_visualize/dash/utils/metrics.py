"""Metric calculation utilities for the dashboard."""

import pandas as pd
import numpy as np
from typing import Optional, List, Dict, Callable

from py_visualize.dash.utils.contracts import canonical_metric_name
from py_yardstick.metrics import r_squared

# Available metrics with display names and calculation functions
AVAILABLE_METRICS = {
    "rmse": {
        "name": "RMSE",
        "description": "Root Mean Squared Error",
        "lower_is_better": True,
    },
    "mae": {
        "name": "MAE",
        "description": "Mean Absolute Error",
        "lower_is_better": True,
    },
    "mape": {
        "name": "MAPE",
        "description": "Mean Absolute Percentage Error",
        "lower_is_better": True,
    },
    "smape": {
        "name": "SMAPE",
        "description": "Symmetric Mean Absolute Percentage Error",
        "lower_is_better": True,
    },
    "r_squared": {
        "name": "R-squared",
        "description": "Coefficient of Determination",
        "lower_is_better": False,
    },
    "mda": {
        "name": "MDA",
        "description": "Mean Directional Accuracy",
        "lower_is_better": False,
    },
    "huber": {
        "name": "Huber",
        "description": "Huber Loss",
        "lower_is_better": True,
    },
}


def calculate_rmse(actuals: np.ndarray, fitted: np.ndarray) -> float:
    """Calculate Root Mean Squared Error."""
    mask = ~(np.isnan(actuals) | np.isnan(fitted))
    if mask.sum() == 0:
        return np.nan
    return np.sqrt(np.mean((actuals[mask] - fitted[mask]) ** 2))


def calculate_mae(actuals: np.ndarray, fitted: np.ndarray) -> float:
    """Calculate Mean Absolute Error."""
    mask = ~(np.isnan(actuals) | np.isnan(fitted))
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs(actuals[mask] - fitted[mask]))


def calculate_mape(actuals: np.ndarray, fitted: np.ndarray) -> float:
    """Calculate Mean Absolute Percentage Error."""
    mask = ~(np.isnan(actuals) | np.isnan(fitted)) & (actuals != 0)
    if mask.sum() == 0:
        return np.nan
    return 100 * np.mean(np.abs((actuals[mask] - fitted[mask]) / actuals[mask]))


def calculate_smape(actuals: np.ndarray, fitted: np.ndarray) -> float:
    """Calculate Symmetric Mean Absolute Percentage Error."""
    mask = ~(np.isnan(actuals) | np.isnan(fitted))
    if mask.sum() == 0:
        return np.nan
    denominator = np.abs(actuals[mask]) + np.abs(fitted[mask])
    # Avoid division by zero
    denominator = np.where(denominator == 0, 1e-10, denominator)
    return 100 * np.mean(2 * np.abs(actuals[mask] - fitted[mask]) / denominator)


def calculate_r_squared(actuals: np.ndarray, fitted: np.ndarray) -> float:
    """R² from :func:`py_yardstick.metrics.r_squared`."""
    frame = r_squared(
        pd.Series(np.asarray(actuals, dtype=float)),
        pd.Series(np.asarray(fitted, dtype=float)),
    )
    value = frame["value"].iloc[0]
    if pd.isna(value):
        return np.nan
    return float(value)


def calculate_mda(actuals: np.ndarray, fitted: np.ndarray) -> float:
    """Calculate Mean Directional Accuracy."""
    mask = ~(np.isnan(actuals) | np.isnan(fitted))
    if mask.sum() < 2:
        return np.nan

    actual_diff = np.diff(actuals[mask])
    fitted_diff = np.diff(fitted[mask])

    correct_direction = np.sign(actual_diff) == np.sign(fitted_diff)
    return 100 * np.mean(correct_direction)


def calculate_huber(actuals: np.ndarray, fitted: np.ndarray, delta: float = 1.0) -> float:
    """Calculate Huber Loss."""
    mask = ~(np.isnan(actuals) | np.isnan(fitted))
    if mask.sum() == 0:
        return np.nan

    residuals = actuals[mask] - fitted[mask]
    abs_residuals = np.abs(residuals)

    quadratic = np.where(abs_residuals <= delta, 0.5 * residuals**2, 0)
    linear = np.where(abs_residuals > delta, delta * (abs_residuals - 0.5 * delta), 0)

    return np.mean(quadratic + linear)


# Metric calculation dispatcher
METRIC_FUNCTIONS: Dict[str, Callable] = {
    "rmse": calculate_rmse,
    "mae": calculate_mae,
    "mape": calculate_mape,
    "smape": calculate_smape,
    "r_squared": calculate_r_squared,
    "mda": calculate_mda,
    "huber": calculate_huber,
}


def calculate_metric(
    actuals: np.ndarray,
    fitted: np.ndarray,
    metric_name: str,
) -> float:
    """
    Calculate a specific metric.

    Parameters
    ----------
    actuals : np.ndarray
        Actual values
    fitted : np.ndarray
        Fitted/predicted values
    metric_name : str
        Name of metric to calculate

    Returns
    -------
    float
        Calculated metric value
    """
    metric_name = canonical_metric_name(metric_name)
    if metric_name not in METRIC_FUNCTIONS:
        raise ValueError(
            f"Unknown metric: {metric_name}. Available: {list(METRIC_FUNCTIONS.keys())}"
        )

    return METRIC_FUNCTIONS[metric_name](
        np.array(actuals, dtype=float), np.array(fitted, dtype=float)
    )


def calculate_dynamic_metrics(
    outputs: pd.DataFrame,
    metric_name: str = "rmse",
    date_freq: str = "Y",
    group_by: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Calculate metrics dynamically by date period.

    Parameters
    ----------
    outputs : pd.DataFrame
        Model outputs with actuals, fitted, date columns
    metric_name : str
        Metric to calculate
    date_freq : str
        Date frequency: 'Y' (year), 'Q' (quarter), 'M' (month)
    group_by : list, optional
        Additional columns to group by (e.g., ['model_unique'])

    Returns
    -------
    pd.DataFrame
        Metrics by period with columns for each time period
    """
    if outputs.empty:
        return pd.DataFrame()

    df = outputs.copy()
    df["date"] = pd.to_datetime(df["date"])

    # Create model_unique column if wflow_id, group, and model columns exist
    if "wflow_id" in df.columns and "group" in df.columns and "model" in df.columns:
        df["model_unique"] = (
            df["wflow_id"].astype(str)
            + " | "
            + df["group"].astype(str)
            + " | "
            + df["model"].astype(str)
        )
    elif "wflow_id" in df.columns and "model" in df.columns:
        df["model_unique"] = df["wflow_id"].astype(str) + " | " + df["model"].astype(str)
    elif "model" in df.columns:
        df["model_unique"] = df["model"].astype(str)

    # Create period column
    if date_freq == "S":
        # Split aggregation: period is train/test
        if "split" not in df.columns:
            return pd.DataFrame()
        df["period"] = df["split"].str.title()  # Train, Test
    elif date_freq == "Y":
        df["period"] = df["date"].dt.year
    elif date_freq == "Q":
        df["period"] = df["date"].dt.to_period("Q").astype(str)
    elif date_freq == "M":
        df["period"] = df["date"].dt.strftime("%Y-%m")
    elif date_freq == "W":
        df["period"] = df["date"].dt.strftime("%Y-W%W")
    elif date_freq == "ML":
        # Month Label: aggregate by month name across all years (Jan, Feb, etc.)
        df["period"] = df["date"].dt.strftime("%b")
    elif date_freq == "D":
        df["period"] = df["date"].dt.strftime("%Y-%m-%d")
    else:
        df["period"] = df["date"].dt.strftime("%Y-%m-%d")

    # Build group columns - use model_unique for unique identification
    if group_by is None:
        group_by = ["model_unique"] if "model_unique" in df.columns else ["model"]

    group_cols = group_by + ["period"]

    # Calculate metric for each group
    def calc_metric(group):
        return calculate_metric(group["actuals"].values, group["fitted"].values, metric_name)

    metrics_df = df.groupby(group_cols).apply(calc_metric).reset_index()
    metrics_df.columns = list(group_cols[:-1]) + ["period", "value"]

    # Pivot to wide format
    pivoted = metrics_df.pivot(index=group_by, columns="period", values="value").reset_index()

    # For Month Label, sort columns by month order
    if date_freq == "ML":
        month_order = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        # Get non-month columns (like 'model')
        non_month_cols = [c for c in pivoted.columns if c not in month_order]
        # Get month columns in order
        existing_months = [m for m in month_order if m in pivoted.columns]
        # Reorder columns: non-month columns first, then months in order
        pivoted = pivoted[non_month_cols + existing_months]

    # For Split, sort columns to ensure Train comes before Test
    if date_freq == "S":
        split_order = ["Train", "Test", "Forecast"]
        # Get non-split columns (like 'model')
        non_split_cols = [c for c in pivoted.columns if c not in split_order]
        # Get split columns in order
        existing_splits = [s for s in split_order if s in pivoted.columns]
        # Reorder columns: non-split columns first, then splits in order
        pivoted = pivoted[non_split_cols + existing_splits]

    # Add total column
    pivoted["Total"] = pivoted.select_dtypes(include=[np.number]).mean(axis=1)

    return pivoted


def get_metrics_from_stats(
    stats: pd.DataFrame,
    model: Optional[str] = None,
    split: Optional[str] = None,
) -> pd.DataFrame:
    """
    Extract metrics from stats DataFrame.

    Parameters
    ----------
    stats : pd.DataFrame
        Stats from extract_outputs()
    model : str, optional
        Filter by model
    split : str, optional
        Filter by split

    Returns
    -------
    pd.DataFrame
        Filtered metrics
    """
    result = stats.copy()

    if model is not None and "model" in result.columns:
        result = result[result["model"] == model]

    if split is not None and "split" in result.columns:
        result = result[result["split"] == split]

    return result


def calculate_cv_metrics(
    cv_results: pd.DataFrame,
    metric_name: str = "rmse",
) -> Dict[str, float]:
    """
    Calculate cross-validation metric statistics.

    Parameters
    ----------
    cv_results : pd.DataFrame
        Cross-validation results
    metric_name : str
        Metric name

    Returns
    -------
    dict
        Dictionary with mean, std, min, max for the metric
    """
    if cv_results.empty:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan}

    # Find metric column
    metric_col = None
    for col in cv_results.columns:
        if metric_name.lower() in col.lower():
            metric_col = col
            break

    if metric_col is None:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan}

    values = cv_results[metric_col].dropna()

    return {
        "mean": values.mean(),
        "std": values.std(),
        "min": values.min(),
        "max": values.max(),
    }
