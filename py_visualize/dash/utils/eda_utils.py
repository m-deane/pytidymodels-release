"""EDA utility functions for datetime features and plot capabilities."""

import pandas as pd
import numpy as np
from typing import Tuple, List, Dict, Any, Optional

# ============================================================================
# DATETIME FEATURE EXTRACTION
# ============================================================================


def extract_datetime_features(
    df: pd.DataFrame,
    datetime_cols: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Extract datetime derivative columns for grouping/coloring.

    Automatically generates year, month, quarter, week, day_of_week,
    month_name, and quarter_name from datetime columns.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    datetime_cols : list, optional
        Specific datetime columns to process. If None, auto-detects.

    Returns
    -------
    Tuple[pd.DataFrame, List[str]]
        Modified DataFrame with new columns and list of new column names
    """
    if df is None or df.empty:
        return df, []

    result = df.copy()

    # Auto-detect datetime columns if not specified
    if datetime_cols is None:
        datetime_cols = result.select_dtypes(include=["datetime64"]).columns.tolist()

    new_features = []

    for col in datetime_cols:
        if col not in result.columns:
            continue

        # Ensure datetime type
        try:
            result[col] = pd.to_datetime(result[col])
        except Exception:
            continue

        # Extract features
        try:
            # Year (numeric, good for trends)
            year_col = f"{col}_year"
            result[year_col] = result[col].dt.year.astype(str)
            new_features.append(year_col)

            # Month (1-12, numeric)
            month_col = f"{col}_month"
            result[month_col] = result[col].dt.month.astype(str).str.zfill(2)
            new_features.append(month_col)

            # Quarter (1-4)
            quarter_col = f"{col}_quarter"
            result[quarter_col] = "Q" + result[col].dt.quarter.astype(str)
            new_features.append(quarter_col)

            # Week of year (1-52)
            week_col = f"{col}_week"
            result[week_col] = "W" + result[col].dt.isocalendar().week.astype(str).str.zfill(2)
            new_features.append(week_col)

            # Day of week (0=Mon, 6=Sun)
            dow_col = f"{col}_day_of_week"
            dow_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
            result[dow_col] = result[col].dt.dayofweek.map(dow_map)
            new_features.append(dow_col)

            # Month name (January, February, etc.)
            month_name_col = f"{col}_month_name"
            result[month_name_col] = result[col].dt.month_name()
            new_features.append(month_name_col)

            # Year-Month combo (2023-01, useful for time series)
            year_month_col = f"{col}_year_month"
            result[year_month_col] = result[col].dt.strftime("%Y-%m")
            new_features.append(year_month_col)

        except Exception as e:
            print(f"Warning: Could not extract features from {col}: {e}")
            continue

    return result, new_features


def get_datetime_derivative_options(
    datetime_cols: List[str],
) -> List[Dict[str, str]]:
    """
    Generate dropdown options for datetime derivatives.

    Parameters
    ----------
    datetime_cols : list
        List of datetime column names

    Returns
    -------
    List[Dict[str, str]]
        Dropdown options with label and value
    """
    options = []

    for col in datetime_cols:
        # Add a group header style option
        options.append(
            {
                "label": f"── {col} derivatives ──",
                "value": f"_header_{col}",
                "disabled": True,
            }
        )

        derivatives = [
            (f"{col}_year", "Year"),
            (f"{col}_quarter", "Quarter"),
            (f"{col}_month", "Month (numeric)"),
            (f"{col}_month_name", "Month Name"),
            (f"{col}_week", "Week"),
            (f"{col}_day_of_week", "Day of Week"),
            (f"{col}_year_month", "Year-Month"),
        ]

        for value, label in derivatives:
            options.append(
                {
                    "label": f"  {label}",
                    "value": value,
                }
            )

    return options


# ============================================================================
# PLOT CAPABILITY MATRIX
# ============================================================================

PLOT_CAPABILITIES = {
    # Beginner plots
    "histogram": {
        "requires_x": True,
        "requires_y": False,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": False,
        "description": "Distribution of a single numeric variable",
        "best_for": "Understanding data distribution, finding outliers",
    },
    "bar": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": False,
        "description": "Compare values across categories",
        "best_for": "Categorical comparisons, aggregated metrics",
    },
    "line": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": False,
        "description": "Show trends over time or sequence",
        "best_for": "Time series, sequential data, trends",
    },
    "scatter": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": True,
        "description": "Relationship between two numeric variables",
        "best_for": "Correlation analysis, outlier detection",
    },
    "box": {
        "requires_x": False,
        "requires_y": True,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": False,
        "description": "Distribution with quartiles and outliers",
        "best_for": "Comparing distributions, finding outliers",
    },
    # Intermediate plots
    "violin": {
        "requires_x": False,
        "requires_y": True,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": False,
        "description": "Distribution shape with density estimation",
        "best_for": "Detailed distribution comparison",
    },
    "density": {
        "requires_x": True,
        "requires_y": False,
        "supports_color": True,
        "supports_facet": False,
        "supports_size": False,
        "description": "Smoothed probability density function",
        "best_for": "Continuous distribution visualization",
    },
    "heatmap": {
        "requires_x": False,
        "requires_y": False,
        "supports_color": False,
        "supports_facet": False,
        "supports_size": False,
        "description": "Correlation matrix between all numeric variables",
        "best_for": "Finding correlated features, multicollinearity",
    },
    "pairplot": {
        "requires_x": False,
        "requires_y": False,
        "supports_color": True,
        "supports_facet": False,
        "supports_size": False,
        "description": "Scatterplot matrix for multiple variables",
        "best_for": "Exploring relationships between many variables",
    },
    "strip": {
        "requires_x": False,
        "requires_y": True,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": False,
        "description": "Individual points along a category axis",
        "best_for": "Seeing individual data points by group",
    },
    # Advanced plots
    "regression": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": True,
        "supports_facet": True,
        "supports_size": False,
        "description": "Scatter with OLS regression line",
        "best_for": "Linear relationship analysis",
    },
    "residual": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": False,
        "supports_facet": False,
        "supports_size": False,
        "description": "Regression residuals vs fitted values",
        "best_for": "Model assumption checking, heteroscedasticity",
    },
    "qq": {
        "requires_x": True,
        "requires_y": False,
        "supports_color": False,
        "supports_facet": False,
        "supports_size": False,
        "description": "Quantile-quantile plot for normality",
        "best_for": "Testing if data follows normal distribution",
    },
    "joint": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": False,
        "supports_facet": False,
        "supports_size": False,
        "description": "Scatter with marginal histograms",
        "best_for": "Bivariate distribution analysis",
    },
    "contour": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": False,
        "supports_facet": False,
        "supports_size": False,
        "description": "2D density contour plot",
        "best_for": "Dense data visualization, density estimation",
    },
    "hexbin": {
        "requires_x": True,
        "requires_y": True,
        "supports_color": False,
        "supports_facet": False,
        "supports_size": False,
        "description": "Hexagonal binning for dense scatter",
        "best_for": "Large datasets, overplotting mitigation",
    },
}


def get_plot_capabilities(plot_type: str) -> Dict[str, Any]:
    """
    Get capabilities for a specific plot type.

    Parameters
    ----------
    plot_type : str
        Plot type identifier

    Returns
    -------
    Dict[str, Any]
        Capability dictionary
    """
    return PLOT_CAPABILITIES.get(
        plot_type,
        {
            "requires_x": True,
            "requires_y": True,
            "supports_color": False,
            "supports_facet": False,
            "supports_size": False,
            "description": "Unknown plot type",
            "best_for": "",
        },
    )


def get_plot_description(plot_type: str) -> str:
    """Get description for plot type."""
    caps = get_plot_capabilities(plot_type)
    return caps.get("description", "")


def get_plot_best_for(plot_type: str) -> str:
    """Get 'best for' text for plot type."""
    caps = get_plot_capabilities(plot_type)
    return caps.get("best_for", "")


# ============================================================================
# DATA SUMMARY UTILITIES
# ============================================================================


def compute_correlation_with_pvalue(
    df: pd.DataFrame,
    x_var: str,
    y_var: str,
) -> Dict[str, float]:
    """
    Compute correlation coefficient and p-value between two variables.

    Parameters
    ----------
    df : pd.DataFrame
        Data
    x_var : str
        First variable
    y_var : str
        Second variable

    Returns
    -------
    Dict[str, float]
        Dictionary with 'r', 'r_squared', and 'p_value'
    """
    from scipy import stats

    if df is None or x_var not in df.columns or y_var not in df.columns:
        return {"r": None, "r_squared": None, "p_value": None}

    # Get clean data
    clean = df[[x_var, y_var]].dropna()

    if len(clean) < 3:
        return {"r": None, "r_squared": None, "p_value": None}

    try:
        r, p_value = stats.pearsonr(clean[x_var], clean[y_var])
        return {
            "r": round(r, 4),
            "r_squared": round(r**2, 4),
            "p_value": round(p_value, 6),
        }
    except Exception:
        return {"r": None, "r_squared": None, "p_value": None}


def compute_regression_stats(
    df: pd.DataFrame,
    x_var: str,
    y_var: str,
) -> Dict[str, Any]:
    """
    Compute regression statistics for annotation.

    Parameters
    ----------
    df : pd.DataFrame
        Data
    x_var : str
        Independent variable
    y_var : str
        Dependent variable

    Returns
    -------
    Dict[str, Any]
        Dictionary with regression statistics
    """
    from scipy import stats

    if df is None or x_var not in df.columns or y_var not in df.columns:
        return {}

    clean = df[[x_var, y_var]].dropna()

    if len(clean) < 3:
        return {}

    try:
        x = clean[x_var].values
        y = clean[y_var].values

        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        return {
            "slope": round(slope, 4),
            "intercept": round(intercept, 4),
            "r": round(r_value, 4),
            "r_squared": round(r_value**2, 4),
            "p_value": round(p_value, 6),
            "std_err": round(std_err, 4),
            "equation": f"y = {slope:.3f}x + {intercept:.3f}",
            "n": len(clean),
        }
    except Exception:
        return {}


# ============================================================================
# DATA TRANSFORMATION UTILITIES
# ============================================================================


def transform_variable(
    series: pd.Series,
    transform: str,
) -> pd.Series:
    """
    Apply transformation to a series.

    Parameters
    ----------
    series : pd.Series
        Input series
    transform : str
        Transformation type: 'none', 'log', 'log10', 'sqrt', 'standardize', 'minmax'

    Returns
    -------
    pd.Series
        Transformed series
    """
    if transform == "none" or transform is None:
        return series

    if transform == "log":
        # Handle non-positive values
        min_val = series.min()
        if min_val <= 0:
            return np.log(series - min_val + 1)
        return np.log(series)

    elif transform == "log10":
        min_val = series.min()
        if min_val <= 0:
            return np.log10(series - min_val + 1)
        return np.log10(series)

    elif transform == "sqrt":
        min_val = series.min()
        if min_val < 0:
            return np.sqrt(series - min_val)
        return np.sqrt(series)

    elif transform == "standardize":
        return (series - series.mean()) / series.std()

    elif transform == "minmax":
        return (series - series.min()) / (series.max() - series.min())

    return series


# ============================================================================
# SAMPLING UTILITIES
# ============================================================================


def smart_sample(
    df: pd.DataFrame,
    max_rows: int = 5000,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, bool]:
    """
    Smart sampling for large datasets.

    Parameters
    ----------
    df : pd.DataFrame
        Input dataframe
    max_rows : int
        Maximum rows to return
    random_state : int
        Random seed for reproducibility

    Returns
    -------
    Tuple[pd.DataFrame, bool]
        Sampled dataframe and boolean indicating if sampling occurred
    """
    if df is None or len(df) <= max_rows:
        return df, False

    return df.sample(n=max_rows, random_state=random_state), True
