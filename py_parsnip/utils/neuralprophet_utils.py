"""
Utility functions for NeuralProphet engine.

Helper functions for formula parsing, data preparation, component extraction,
and device management specific to NeuralProphet models.
"""

import pandas as pd
import numpy as np
import warnings


def parse_neural_prophet_formula(formula, data):
    """
    Parse formula to extract outcome, date column, and regressors for NeuralProphet.

    Parameters
    ----------
    formula : str
        Formula string (e.g., "y ~ date + regressor1 + regressor2")
    data : pd.DataFrame
        Data containing the columns

    Returns
    -------
    dict
        Dictionary with keys:
        - 'outcome': str, name of outcome variable
        - 'date_col': str, name of date column (first datetime column or 'date')
        - 'regressors': list of str, names of regressor columns

    Examples
    --------
    >>> formula = "sales ~ date + temperature + humidity"
    >>> result = parse_neural_prophet_formula(formula, data)
    >>> result
    {'outcome': 'sales', 'date_col': 'date', 'regressors': ['temperature', 'humidity']}
    """
    # Split formula into outcome and predictors
    if "~" not in formula:
        raise ValueError(f"Formula must contain '~', got: {formula}")

    outcome_str, predictor_str = formula.split("~")
    outcome = outcome_str.strip()

    # Parse predictors
    predictor_str = predictor_str.strip()

    # Handle dot notation (. means all columns except outcome)
    if predictor_str == "." or " . " in predictor_str or predictor_str.endswith(" ."):
        # Get all columns except outcome
        all_cols = [col for col in data.columns if col != outcome]
    else:
        # Split by + and clean
        all_cols = [p.strip() for p in predictor_str.split("+")]

    # Find date column (first datetime column or column named 'date'/'ds')
    date_col = None
    regressors = []

    for col in all_cols:
        if col in data.columns:
            if pd.api.types.is_datetime64_any_dtype(data[col]):
                if date_col is None:
                    date_col = col
            elif col.lower() in ["date", "ds", "datetime", "timestamp"]:
                # Named like a date column, might be string that needs conversion
                date_col = col
            else:
                # It's a regressor
                regressors.append(col)

    # If no date column found in formula, scan the actual data columns.
    # The workflow executor auto-excludes datetime columns from formulas,
    # so the date column is typically in the data but not the formula.
    if date_col is None:
        for col in data.columns:
            if col == outcome:
                continue
            if pd.api.types.is_datetime64_any_dtype(data[col]):
                date_col = col
                break
            if col.lower() in ["date", "ds", "datetime", "timestamp"]:
                date_col = col
                break

    # If still no date column found, raise error
    if date_col is None:
        raise ValueError(
            f"No datetime column found in formula or data. Please include a date column "
            f"in the data. Available columns: {list(data.columns)}"
        )

    return {"outcome": outcome, "date_col": date_col, "regressors": regressors}


def prepare_neuralprophet_data(data, outcome_col, date_col, regressors=None):
    """
    Prepare DataFrame for NeuralProphet (requires 'ds' and 'y' columns).

    Parameters
    ----------
    data : pd.DataFrame
        Raw data
    outcome_col : str
        Name of outcome column
    date_col : str
        Name of date column
    regressors : list of str or None, default=None
        Names of regressor columns to include

    Returns
    -------
    pd.DataFrame
        DataFrame with 'ds' (datetime), 'y' (outcome), and regressor columns
    dict
        Mapping of original column names to NeuralProphet format

    Examples
    --------
    >>> data = pd.DataFrame({'date': dates, 'sales': values, 'temp': temps})
    >>> np_data, mapping = prepare_neuralprophet_data(data, 'sales', 'date', ['temp'])
    >>> np_data.columns
    Index(['ds', 'y', 'temp'])
    """
    # Create copy to avoid modifying original
    np_data = data.copy()

    # Ensure date column is datetime
    if not pd.api.types.is_datetime64_any_dtype(np_data[date_col]):
        np_data[date_col] = pd.to_datetime(np_data[date_col])

    # Create mapping
    mapping = {"ds": date_col, "y": outcome_col}

    # Rename columns for NeuralProphet
    rename_dict = {date_col: "ds", outcome_col: "y"}
    np_data = np_data.rename(columns=rename_dict)

    # Select columns to keep
    cols_to_keep = ["ds", "y"]
    if regressors:
        cols_to_keep.extend(regressors)
        for reg in regressors:
            mapping[reg] = reg

    # Filter to only needed columns
    np_data = np_data[cols_to_keep]

    return np_data, mapping


def detect_device(device_arg):
    """
    Auto-detect GPU availability or use specified device.

    Parameters
    ----------
    device_arg : str or None
        User-specified device: 'cpu', 'cuda', or None (auto-detect)

    Returns
    -------
    str
        Device to use: 'cpu' or 'cuda'

    Examples
    --------
    >>> device = detect_device(None)  # Auto-detect
    >>> device
    'cpu'  # or 'cuda' if GPU available

    >>> device = detect_device('cpu')  # Force CPU
    >>> device
    'cpu'
    """
    if device_arg is not None:
        # User specified device
        return device_arg

    # Auto-detect
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
        else:
            return "cpu"
    except ImportError:
        warnings.warn(
            "PyTorch not installed. Defaulting to CPU. " "Install with: pip install torch"
        )
        return "cpu"


def extract_neural_prophet_components(model, history_df):
    """
    Extract trend, seasonality, and AR components from fitted NeuralProphet model.

    Parameters
    ----------
    model : NeuralProphet
        Fitted NeuralProphet model
    history_df : pd.DataFrame
        Historical data in NeuralProphet format (ds, y columns)

    Returns
    -------
    pd.DataFrame
        DataFrame with component columns:
        - trend: Trend component
        - seasonal: Combined seasonal component (sum of all seasonal patterns)
        - ar: Autoregressive component (if n_lags > 0)
        - Individual seasonal components (yearly, weekly, daily) also included

    Examples
    --------
    >>> components = extract_neural_prophet_components(model, history_df)
    >>> components.columns
    Index(['trend', 'seasonal', 'ar', 'yearly', 'weekly'])
    """
    # Use NeuralProphet's predict method with decompose=True to get components
    try:
        forecast = model.predict(history_df, decompose=True)
    except Exception as e:
        warnings.warn(f"Could not extract components: {e}")
        return pd.DataFrame()

    # Extract available components
    components_df = pd.DataFrame(index=history_df.index)

    # Trend component
    if "trend" in forecast.columns:
        components_df["trend"] = forecast["trend"].values
    else:
        components_df["trend"] = 0.0

    # Seasonality components - extract individual patterns
    seasonal_sum = 0.0
    for season in ["yearly", "weekly", "daily"]:
        col_name = f"season_{season}"
        if col_name in forecast.columns:
            seasonal_values = forecast[col_name].values
            components_df[season] = seasonal_values
            seasonal_sum = seasonal_sum + seasonal_values

    # Combined seasonal component (sum of all seasonal patterns)
    components_df["seasonal"] = seasonal_sum

    # AR component (if n_lags > 0)
    # NeuralProphet may return 'ar' column directly or 'ar1', 'ar2', etc.
    if "ar" in forecast.columns:
        components_df["ar"] = forecast["ar"].values
    else:
        # Check for individual AR lag columns (ar1, ar2, etc.)
        ar_cols = [col for col in forecast.columns if col.startswith("ar") and col[2:].isdigit()]
        if ar_cols:
            # Sum all AR lag components
            components_df["ar"] = forecast[ar_cols].sum(axis=1).values
        else:
            # No AR component
            components_df["ar"] = 0.0

    # Regressor components (if any)
    for col in forecast.columns:
        if col.startswith("regressor_"):
            reg_name = col.replace("regressor_", "")
            components_df[reg_name] = forecast[col].values

    return components_df


def calculate_ar_partial_r2(actuals, trend, seasonal, ar):
    """
    Calculate partial R² showing AR component's incremental contribution.

    Partial R² measures how much the AR component improves predictions beyond
    the baseline trend + seasonal model. It answers: "How much does AR-Net
    improve the forecast?"

    Formula:
        Partial R² = (SSE_base - SSE_full) / SSE_base
        where:
        - SSE_base = error without AR (trend + seasonal only)
        - SSE_full = error with AR (trend + seasonal + ar)

    Parameters
    ----------
    actuals : array-like
        True values (y)
    trend : array-like
        Trend component from NeuralProphet
    seasonal : array-like
        Combined seasonal component (sum of all seasonal patterns)
    ar : array-like
        AR component from AR-Net

    Returns
    -------
    float or None
        Partial R² value in range [0, 1], or None if calculation fails
        - 0.0: AR provides no improvement over trend + seasonal
        - 1.0: AR eliminates all remaining error (perfect fit)
        - None: Calculation failed (insufficient data, all NaN, etc.)

    Notes
    -----
    - NaN and infinite values are automatically filtered out
    - If AR component is all zeros (no AR-Net used), returns 0.0
    - Negative partial R² values (AR harms fit) are clipped to 0.0
    - If baseline SSE is 0 (perfect trend+seasonal fit), returns None

    Examples
    --------
    >>> actuals = np.array([1, 2, 3, 4, 5])
    >>> trend = np.array([1.1, 2.0, 2.9, 4.1, 5.0])
    >>> seasonal = np.array([0, 0, 0, 0, 0])
    >>> ar = np.array([-0.1, 0, 0.1, -0.1, 0])
    >>> calculate_ar_partial_r2(actuals, trend, seasonal, ar)
    0.25  # AR reduces error by 25%
    """
    # Convert to numpy arrays
    y = np.asarray(actuals)
    t = np.asarray(trend)
    s = np.asarray(seasonal)
    a = np.asarray(ar)

    # Remove NaN and infinite values
    mask = np.isfinite(y) & np.isfinite(t) & np.isfinite(s) & np.isfinite(a)
    if mask.sum() == 0:
        # No valid observations
        return None

    # Filter to valid observations only
    y = y[mask]
    t = t[mask]
    s = s[mask]
    a = a[mask]

    # Check if AR is active (all zeros means no AR)
    if np.allclose(a, 0, atol=1e-10):
        return 0.0

    # Calculate SSE without AR (baseline: trend + seasonal only)
    predictions_base = t + s
    sse_base = np.sum((y - predictions_base) ** 2)

    # Calculate SSE with AR (full model: trend + seasonal + ar)
    predictions_full = t + s + a
    sse_full = np.sum((y - predictions_full) ** 2)

    # Check for edge case: perfect baseline fit
    if sse_base == 0:
        return None

    # Calculate partial R²
    partial_r2 = (sse_base - sse_full) / sse_base

    # Clip to [0, 1] range
    # Negative values mean AR harmed the fit (overfitting), treat as 0
    # Values > 1 shouldn't happen mathematically, but clip for safety
    partial_r2 = max(0.0, min(1.0, partial_r2))

    return partial_r2


def calculate_component_r2(actuals, components_df):
    """
    Calculate R² contribution for each component.

    This function calculates both standard R² for individual components and
    partial R² for the AR component (showing incremental improvement beyond
    trend + seasonal).

    Parameters
    ----------
    actuals : pd.Series or np.ndarray
        Actual values
    components_df : pd.DataFrame
        DataFrame with component columns (trend, seasonal, ar, etc.)
        Must contain 'trend', 'seasonal', and 'ar' for AR partial R² calculation

    Returns
    -------
    dict
        Dictionary mapping component name to R² value
        - Standard components (trend, seasonal, etc.): standard R²
        - 'ar_partial_r2': Partial R² showing AR's incremental contribution
        - 'ar_active': Boolean indicating if AR component is non-zero

    Examples
    --------
    >>> r2_by_component = calculate_component_r2(actuals, components_df)
    >>> r2_by_component
    {'trend': 0.85, 'seasonal': 0.10, 'ar': 0.05, 'ar_partial_r2': 0.12, 'ar_active': True}
    """
    from sklearn.metrics import r2_score

    component_r2 = {}

    # Convert actuals to numpy array
    y_true = np.asarray(actuals)

    # Calculate R² for each component
    for col in components_df.columns:
        component_vals = components_df[col].values

        # Skip if component has NaN or inf
        if np.any(~np.isfinite(component_vals)):
            component_r2[col] = np.nan
            continue

        # Calculate R² for this component vs actuals
        try:
            r2 = r2_score(y_true, component_vals)
            component_r2[col] = r2
        except Exception:
            component_r2[col] = np.nan

    # Calculate AR Partial R² (incremental contribution beyond trend + seasonal)
    if all(col in components_df.columns for col in ["ar", "trend", "seasonal"]):
        ar_partial = calculate_ar_partial_r2(
            actuals=y_true,
            trend=components_df["trend"].values,
            seasonal=components_df["seasonal"].values,
            ar=components_df["ar"].values,
        )
        # Add to dict (use 0.0 if calculation failed)
        component_r2["ar_partial_r2"] = ar_partial if ar_partial is not None else 0.0

        # Check if AR is active (non-zero)
        ar_vals = components_df["ar"].values
        component_r2["ar_active"] = not np.allclose(ar_vals, 0, atol=1e-10)
    else:
        # Missing required components for AR partial R²
        component_r2["ar_partial_r2"] = 0.0
        component_r2["ar_active"] = False

    return component_r2


def validate_data_for_ar(data, n_lags, seasonal_period=None):
    """
    Validate that data has sufficient observations for AR-Net.

    Parameters
    ----------
    data : pd.DataFrame
        Data to validate
    n_lags : int
        Number of lags for AR-Net
    seasonal_period : int or None, default=None
        Seasonal period (e.g., 7 for weekly, 365 for yearly)

    Returns
    -------
    bool
        True if data is sufficient, False otherwise

    Raises
    ------
    ValueError
        If data is insufficient with clear error message

    Examples
    --------
    >>> validate_data_for_ar(data, n_lags=7)  # Check for 7-lag AR
    True

    >>> validate_data_for_ar(small_data, n_lags=30)  # Insufficient data
    ValueError: n_lags=30 requires at least 60 observations...
    """
    if n_lags == 0:
        return True  # No validation needed

    # Calculate minimum required observations
    # Heuristic: at least 2x n_lags, or n_lags + seasonal_period
    if seasonal_period:
        min_required = max(n_lags * 2, n_lags + seasonal_period)
    else:
        min_required = n_lags * 2

    if len(data) < min_required:
        raise ValueError(
            f"n_lags={n_lags} requires at least {min_required} observations, "
            f"but data has {len(data)} observations. "
            f"Either reduce n_lags or provide more data."
        )

    return True
