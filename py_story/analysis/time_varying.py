"""
Time-varying feature importance for time series models (Phase 5).

Analyzes how feature importance changes over time, useful for
understanding evolving patterns in time series forecasting.

Usage:
    from py_story.analysis import analyze_time_varying_importance

    tv_importance = analyze_time_varying_importance(fit, data, date_col='date')
"""

import pandas as pd
import numpy as np
import warnings

from py_parsnip.model_spec import ModelFit


def analyze_time_varying_importance(
    fit: "ModelFit",
    data: pd.DataFrame,
    date_col: str,
    target_col: str,
    window_size: str = "3 months",
    method: str = "shap",
) -> pd.DataFrame:
    """
    Analyze time-varying feature importance.

    Computes feature importance over rolling time windows to identify
    how importance evolves over time.

    Parameters
    ----------
    fit : ModelFit
        Fitted model
    data : pd.DataFrame
        Time series data with date column
    date_col : str
        Name of date column
    target_col : str
        Name of target variable
    window_size : str
        Rolling window size: an integer and a unit of ``month(s)``, ``year(s)``,
        ``week(s)`` or ``day(s)`` (e.g., '3 months', '26 weeks'). Windows overlap by
        50% and the last one ends on the final date in ``data``.
    method : str
        Importance method ('shap', 'permutation', 'coefficients')

    Returns
    -------
    pd.DataFrame
        Time-varying importance with columns:
        - date: Window end date
        - feature: Feature name
        - importance: Importance value
        - importance_rank: Rank within window

    Examples
    --------
    >>> tv_imp = analyze_time_varying_importance(
    ...     fit,
    ...     data,
    ...     date_col='date',
    ...     target_col='sales',
    ...     window_size='6 months'
    ... )
    >>> # Plot importance over time
    >>> import plotly.express as px
    >>> fig = px.line(tv_imp, x='date', y='importance', color='feature')
    """
    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(data[date_col]):
        data = data.copy()
        data[date_col] = pd.to_datetime(data[date_col])

    # Sort by date
    data = data.sort_values(date_col)

    # Create rolling windows
    windows = _create_rolling_windows(data, date_col, window_size)

    # Compute importance for each window
    results = []

    for window_end, window_data in windows:
        if len(window_data) < 30:  # Skip small windows
            continue

        # Compute importance for this window
        if method == "shap":
            importance = _compute_shap_importance(fit, window_data, target_col)
        elif method == "permutation":
            importance = _compute_permutation_importance(
                fit, window_data, target_col, exclude=[date_col]
            )
        elif method == "coefficients":
            importance = _compute_coefficient_importance(fit)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Add window info
        for feature, imp_value in importance.items():
            results.append({"date": window_end, "feature": feature, "importance": imp_value})

    # Convert to DataFrame
    tv_df = pd.DataFrame(results)

    if len(tv_df) == 0:
        warnings.warn("No time-varying importance computed. Check data and window size.")
        return pd.DataFrame(columns=["date", "feature", "importance", "importance_rank"])

    # Add ranks within each window
    tv_df["importance_rank"] = tv_df.groupby("date")["importance"].rank(ascending=False)

    return tv_df


def _create_rolling_windows(data: pd.DataFrame, date_col: str, window_size: str):
    """Create rolling time windows, the last one ending on the final date.

    Windows overlap by 50% and are anchored at the final observation date and
    stepped backwards, so the most recent weeks are always inside a window. The
    list is returned oldest first. Window dates therefore differ from the old
    forward-stepping scheme, which stopped up to a step short of the end.
    """
    parts = window_size.split()
    unit = window_size.lower()
    try:
        count = int(parts[0])
    except (ValueError, IndexError):
        count = None
    if count is not None and count < 1:
        count = None

    if count is not None and "month" in unit:
        offset = pd.DateOffset(months=count)
        step = pd.DateOffset(months=max(1, count // 2))  # 50% overlap
    elif count is not None and "year" in unit:
        offset = pd.DateOffset(years=count)
        step = pd.DateOffset(months=max(1, count * 6))  # 50% overlap (6 months per year)
    elif count is not None and "week" in unit:
        offset = pd.DateOffset(weeks=count)
        step = pd.DateOffset(weeks=max(1, count // 2))  # 50% overlap
    elif count is not None and "day" in unit:
        offset = pd.DateOffset(days=count)
        step = pd.DateOffset(days=max(1, count // 2))  # 50% overlap
    else:
        raise ValueError(
            f"Cannot parse window size: {window_size!r}. Use a positive integer followed "
            "by 'month(s)', 'year(s)', 'week(s)' or 'day(s)', e.g. '3 months'."
        )

    min_date = data[date_col].min()
    max_date = data[date_col].max()

    windows = []
    current_end = max_date
    while current_end - offset >= min_date:
        window_start = current_end - offset
        window_data = data[(data[date_col] >= window_start) & (data[date_col] <= current_end)]
        windows.append((current_end, window_data))
        current_end -= step

    windows.reverse()
    return windows


def _compute_shap_importance(fit, data, target_col):
    """Mean absolute SHAP value per feature over one window.

    ``fit.explain()`` returns a long frame, one row per observation and
    variable (``variable``, ``shap_value``, ``abs_shap``); it is aggregated
    here to ``mean(|shap|)`` per variable. Errors from ``explain()`` (e.g. a
    raw-path time-series engine, which has no SHAP) propagate: an empty result
    would read as "no feature matters".
    """
    shap_result = fit.explain(data)
    if not isinstance(shap_result, pd.DataFrame) or "variable" not in shap_result.columns:
        raise ValueError(
            "fit.explain() did not return the long SHAP frame (columns 'variable' and "
            f"'abs_shap' or 'shap_value'); got {type(shap_result).__name__}"
        )
    if "abs_shap" in shap_result.columns:
        magnitude = pd.to_numeric(shap_result["abs_shap"], errors="coerce")
    elif "shap_value" in shap_result.columns:
        magnitude = pd.to_numeric(shap_result["shap_value"], errors="coerce").abs()
    else:
        raise ValueError("fit.explain() returned no 'abs_shap' or 'shap_value' column")
    means = magnitude.groupby(shap_result["variable"], sort=False).mean()
    return {str(feature): float(value) for feature, value in means.items()}


def _compute_permutation_importance(fit, data, target_col, exclude=(), random_state=42):
    """Compute permutation importance for window.

    One seeded shuffle per column (``random_state``), so repeated calls agree. The
    columns in ``exclude`` (the date column) are not features and are not shuffled.
    """
    rng = np.random.default_rng(random_state)
    baseline_pred = fit.predict(data)
    baseline_error = np.mean((data[target_col].values - baseline_pred[".pred"].values) ** 2)

    importance = {}
    features = [col for col in data.columns if col != target_col and col not in set(exclude)]

    for feature in features:
        # Permute feature
        data_perm = data.copy()
        data_perm[feature] = rng.permutation(data_perm[feature].values)

        # Get error with permuted feature
        perm_pred = fit.predict(data_perm)
        perm_error = np.mean((data[target_col].values - perm_pred[".pred"].values) ** 2)

        # Importance = increase in error
        importance[feature] = max(0, perm_error - baseline_error)

    return importance


def _compute_coefficient_importance(fit):
    """Get coefficient-based importance (static)."""
    # Extract coefficients from fit
    outputs, coeffs, stats = fit.extract_outputs()

    if len(coeffs) == 0:
        return {}

    name_col = next((c for c in ("variable", "term", "feature") if c in coeffs.columns), None)
    if name_col is None:
        raise ValueError("No variable/term column in the coefficients frame")

    importance = {}
    for _, row in coeffs.iterrows():
        if row[name_col] != "Intercept":
            importance[row[name_col]] = abs(row["coefficient"])

    return importance
