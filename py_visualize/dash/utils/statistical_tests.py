"""Statistical tests utility functions for EDA tab.

Provides comprehensive statistical diagnostics including:
- Distribution tests (Shapiro-Wilk, skewness, kurtosis)
- Stationarity tests (ADF, KPSS)
- Autocorrelation tests (Ljung-Box)
- Relationship tests (Pearson, Spearman, Granger causality)
- Regression diagnostics (VIF, Breusch-Pagan)
"""

import inspect
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Any, Union
from scipy import stats
import warnings


def _granger_call_kwargs(grangercausalitytests, **kwargs):
    """Pass ``verbose=False`` only when this statsmodels still accepts it.

    0.15 removed the argument. Older releases print the full test unless
    it is set.
    """
    if "verbose" in inspect.signature(grangercausalitytests).parameters:
        kwargs["verbose"] = False
    return kwargs


# =============================================================================
# THRESHOLDS FOR TRAFFIC LIGHTS
# =============================================================================

THRESHOLDS = {
    # Distribution tests
    "shapiro_p": 0.05,  # p > 0.05 = normal (green)
    "skewness_low": 0.5,  # |skew| < 0.5 = symmetric (green)
    "skewness_high": 1.0,  # |skew| > 1.0 = highly skewed (red)
    "kurtosis_normal": 3.0,  # excess kurtosis ~0 is normal
    "kurtosis_low": 1.0,  # |excess_kurt| < 1 = normal (green)
    "kurtosis_high": 2.0,  # |excess_kurt| > 2 = heavy/light tails (red)
    # Stationarity tests
    "adf_p": 0.05,  # p < 0.05 = stationary (green)
    "kpss_p": 0.05,  # p > 0.05 = stationary (green)
    # Autocorrelation
    "ljung_box_p": 0.05,  # p > 0.05 = no autocorrelation (green)
    # Correlation
    "correlation_weak": 0.3,  # |r| < 0.3 = weak
    "correlation_moderate": 0.5,  # |r| 0.3-0.5 = moderate
    "correlation_strong": 0.7,  # |r| > 0.7 = strong
    # VIF
    "vif_low": 5.0,  # VIF < 5 = acceptable (green)
    "vif_high": 10.0,  # VIF > 10 = problematic (red)
    # Heteroscedasticity
    "breusch_pagan_p": 0.05,  # p > 0.05 = homoscedastic (green)
    # Granger causality
    "granger_p": 0.05,  # p < 0.05 = Granger causes (green)
}


# =============================================================================
# TRAFFIC LIGHT HELPERS
# =============================================================================


def get_traffic_light(
    value: float,
    test_type: str,
    reverse: bool = False,
) -> Dict[str, str]:
    """
    Determine traffic light color and interpretation.

    Parameters
    ----------
    value : float
        Test statistic or p-value
    test_type : str
        Type of test for threshold lookup
    reverse : bool
        If True, reverse the color logic (higher = better)

    Returns
    -------
    dict
        {'color': 'green'|'yellow'|'red'|'gray', 'icon': emoji}
    """
    if pd.isna(value) or value is None:
        return {"color": "gray", "icon": "⚪"}

    # P-value based tests where p > threshold is good
    p_value_good_high = ["shapiro_p", "kpss_p", "ljung_box_p", "breusch_pagan_p"]

    # P-value based tests where p < threshold is good
    p_value_good_low = ["adf_p", "granger_p", "correlation_p"]

    if test_type in p_value_good_high:
        if value > THRESHOLDS.get(test_type, 0.05):
            return {"color": "green", "icon": "🟢"}
        elif value > THRESHOLDS.get(test_type, 0.05) / 5:  # e.g., > 0.01
            return {"color": "yellow", "icon": "🟡"}
        else:
            return {"color": "red", "icon": "🔴"}

    elif test_type in p_value_good_low:
        if value < THRESHOLDS.get(test_type, 0.05):
            return {"color": "green", "icon": "🟢"}
        elif value < THRESHOLDS.get(test_type, 0.05) * 2:  # e.g., < 0.10
            return {"color": "yellow", "icon": "🟡"}
        else:
            return {"color": "red", "icon": "🔴"}

    elif test_type == "skewness":
        abs_val = abs(value)
        if abs_val < THRESHOLDS["skewness_low"]:
            return {"color": "green", "icon": "🟢"}
        elif abs_val < THRESHOLDS["skewness_high"]:
            return {"color": "yellow", "icon": "🟡"}
        else:
            return {"color": "red", "icon": "🔴"}

    elif test_type == "kurtosis":
        # Excess kurtosis (normal = 0)
        excess = value - 3 if value > 2 else value  # Handle both raw and excess
        abs_excess = abs(excess)
        if abs_excess < THRESHOLDS["kurtosis_low"]:
            return {"color": "green", "icon": "🟢"}
        elif abs_excess < THRESHOLDS["kurtosis_high"]:
            return {"color": "yellow", "icon": "🟡"}
        else:
            return {"color": "red", "icon": "🔴"}

    elif test_type == "vif":
        if value < THRESHOLDS["vif_low"]:
            return {"color": "green", "icon": "🟢"}
        elif value < THRESHOLDS["vif_high"]:
            return {"color": "yellow", "icon": "🟡"}
        else:
            return {"color": "red", "icon": "🔴"}

    elif test_type == "correlation":
        abs_val = abs(value)
        if abs_val > THRESHOLDS["correlation_strong"]:
            return {"color": "green", "icon": "🟢"}
        elif abs_val > THRESHOLDS["correlation_moderate"]:
            return {"color": "yellow", "icon": "🟡"}
        else:
            return {"color": "red", "icon": "🔴"}

    return {"color": "gray", "icon": "⚪"}


# =============================================================================
# DISTRIBUTION TESTS
# =============================================================================


def test_shapiro_wilk(series: pd.Series) -> Dict[str, Any]:
    """
    Shapiro-Wilk test for normality.

    H0: Data is normally distributed
    H1: Data is not normally distributed

    Parameters
    ----------
    series : pd.Series
        Numeric data series

    Returns
    -------
    dict
        Test results with statistic, p_value, pass, interpretation
    """
    clean = series.dropna()

    if len(clean) < 3:
        return {
            "test": "Shapiro-Wilk",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 3)",
            "traffic_light": get_traffic_light(None, "shapiro_p"),
        }

    # Shapiro-Wilk has a limit of 5000 samples
    if len(clean) > 5000:
        clean = clean.sample(5000, random_state=42)
        note = " (sampled to 5000)"
    else:
        note = ""

    try:
        stat, p_value = stats.shapiro(clean)
        passed = p_value > THRESHOLDS["shapiro_p"]

        if passed:
            interpretation = f"Data appears normally distributed{note}"
        else:
            interpretation = f"Data deviates from normal distribution{note}"

        return {
            "test": "Shapiro-Wilk",
            "statistic": round(stat, 4),
            "p_value": round(p_value, 4),
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(p_value, "shapiro_p"),
            "n": len(clean),
        }
    except Exception as e:
        return {
            "test": "Shapiro-Wilk",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "shapiro_p"),
        }


def test_skewness(series: pd.Series) -> Dict[str, Any]:
    """
    Calculate skewness of distribution.

    Skewness measures asymmetry:
    - 0 = symmetric (normal)
    - > 0 = right-skewed (tail to the right)
    - < 0 = left-skewed (tail to the left)

    Parameters
    ----------
    series : pd.Series
        Numeric data series

    Returns
    -------
    dict
        Skewness value and interpretation
    """
    clean = series.dropna()

    if len(clean) < 3:
        return {
            "test": "Skewness",
            "value": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 3)",
            "traffic_light": get_traffic_light(None, "skewness"),
        }

    try:
        skew = stats.skew(clean)
        abs_skew = abs(skew)

        if abs_skew < THRESHOLDS["skewness_low"]:
            interpretation = "Approximately symmetric"
            passed = True
        elif abs_skew < THRESHOLDS["skewness_high"]:
            direction = "right" if skew > 0 else "left"
            interpretation = f"Moderately {direction}-skewed"
            passed = True
        else:
            direction = "right" if skew > 0 else "left"
            interpretation = f"Highly {direction}-skewed"
            passed = False

        return {
            "test": "Skewness",
            "value": round(skew, 4),
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(skew, "skewness"),
        }
    except Exception as e:
        return {
            "test": "Skewness",
            "value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "skewness"),
        }


def test_kurtosis(series: pd.Series) -> Dict[str, Any]:
    """
    Calculate kurtosis (tail heaviness).

    Excess kurtosis (Fisher's definition):
    - 0 = normal (mesokurtic)
    - > 0 = heavy tails, sharp peak (leptokurtic)
    - < 0 = light tails, flat peak (platykurtic)

    Parameters
    ----------
    series : pd.Series
        Numeric data series

    Returns
    -------
    dict
        Kurtosis value and interpretation
    """
    clean = series.dropna()

    if len(clean) < 4:
        return {
            "test": "Kurtosis",
            "value": None,
            "excess_kurtosis": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 4)",
            "traffic_light": get_traffic_light(None, "kurtosis"),
        }

    try:
        # Fisher=True gives excess kurtosis (normal = 0)
        kurt = stats.kurtosis(clean, fisher=True)

        if abs(kurt) < THRESHOLDS["kurtosis_low"]:
            interpretation = "Normal tails (mesokurtic)"
            passed = True
        elif abs(kurt) < THRESHOLDS["kurtosis_high"]:
            if kurt > 0:
                interpretation = "Slightly heavy tails"
            else:
                interpretation = "Slightly light tails"
            passed = True
        else:
            if kurt > 0:
                interpretation = "Heavy tails, sharp peak (leptokurtic)"
            else:
                interpretation = "Light tails, flat peak (platykurtic)"
            passed = False

        return {
            "test": "Kurtosis",
            "value": round(kurt + 3, 4),  # Raw kurtosis
            "excess_kurtosis": round(kurt, 4),
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(kurt, "kurtosis"),
        }
    except Exception as e:
        return {
            "test": "Kurtosis",
            "value": None,
            "excess_kurtosis": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "kurtosis"),
        }


# =============================================================================
# STATIONARITY TESTS
# =============================================================================


def test_adf(series: pd.Series, maxlag: Optional[int] = None) -> Dict[str, Any]:
    """
    Augmented Dickey-Fuller test for stationarity.

    H0: Series has a unit root (non-stationary)
    H1: Series is stationary

    Parameters
    ----------
    series : pd.Series
        Time series data
    maxlag : int, optional
        Maximum lag to consider

    Returns
    -------
    dict
        Test results with statistic, p_value, critical values
    """
    clean = series.dropna()

    if len(clean) < 10:
        return {
            "test": "ADF (Augmented Dickey-Fuller)",
            "statistic": None,
            "p_value": None,
            "critical_values": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 10)",
            "traffic_light": get_traffic_light(None, "adf_p"),
        }

    try:
        from statsmodels.tsa.stattools import adfuller

        result = adfuller(clean, maxlag=maxlag, autolag="AIC")
        stat, p_value, usedlag, nobs, critical_values, icbest = result

        passed = p_value < THRESHOLDS["adf_p"]

        if passed:
            interpretation = "Series is stationary (no unit root)"
        else:
            interpretation = "Series is non-stationary (has unit root)"

        return {
            "test": "ADF (Augmented Dickey-Fuller)",
            "statistic": round(stat, 4),
            "p_value": round(p_value, 4),
            "critical_values": {k: round(v, 4) for k, v in critical_values.items()},
            "used_lag": usedlag,
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(p_value, "adf_p"),
        }
    except ImportError:
        return {
            "test": "ADF (Augmented Dickey-Fuller)",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": "statsmodels not installed",
            "traffic_light": get_traffic_light(None, "adf_p"),
        }
    except Exception as e:
        return {
            "test": "ADF (Augmented Dickey-Fuller)",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "adf_p"),
        }


def test_kpss(series: pd.Series, regression: str = "c") -> Dict[str, Any]:
    """
    KPSS test for stationarity.

    H0: Series is stationary
    H1: Series has a unit root (non-stationary)

    Note: KPSS and ADF have opposite null hypotheses!

    Parameters
    ----------
    series : pd.Series
        Time series data
    regression : str
        'c' for constant (level stationarity)
        'ct' for constant + trend (trend stationarity)

    Returns
    -------
    dict
        Test results
    """
    clean = series.dropna()

    if len(clean) < 10:
        return {
            "test": "KPSS",
            "statistic": None,
            "p_value": None,
            "critical_values": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 10)",
            "traffic_light": get_traffic_light(None, "kpss_p"),
        }

    try:
        from statsmodels.tsa.stattools import kpss

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stat, p_value, lags, critical_values = kpss(clean, regression=regression)

        # KPSS: p > 0.05 means stationary (we FAIL to reject null of stationarity)
        passed = p_value > THRESHOLDS["kpss_p"]

        if passed:
            interpretation = "Series is stationary"
        else:
            interpretation = "Series is non-stationary"

        return {
            "test": "KPSS",
            "statistic": round(stat, 4),
            "p_value": round(p_value, 4) if p_value > 0.01 else "<0.01",
            "critical_values": {k: round(v, 4) for k, v in critical_values.items()},
            "lags_used": lags,
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(
                p_value if isinstance(p_value, float) else 0.001, "kpss_p"
            ),
        }
    except ImportError:
        return {
            "test": "KPSS",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": "statsmodels not installed",
            "traffic_light": get_traffic_light(None, "kpss_p"),
        }
    except Exception as e:
        return {
            "test": "KPSS",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "kpss_p"),
        }


# =============================================================================
# AUTOCORRELATION TESTS
# =============================================================================


def test_ljung_box(series: pd.Series, lags: int = 10) -> Dict[str, Any]:
    """
    Ljung-Box test for autocorrelation.

    H0: No autocorrelation up to lag k
    H1: Autocorrelation exists

    Parameters
    ----------
    series : pd.Series
        Time series or residuals
    lags : int
        Number of lags to test

    Returns
    -------
    dict
        Test results
    """
    clean = series.dropna()

    if len(clean) < lags + 1:
        return {
            "test": "Ljung-Box",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": f"Insufficient data (n < {lags + 1})",
            "traffic_light": get_traffic_light(None, "ljung_box_p"),
        }

    try:
        from statsmodels.stats.diagnostic import acorr_ljungbox

        result = acorr_ljungbox(clean, lags=[lags], return_df=True)
        stat = result["lb_stat"].values[0]
        p_value = result["lb_pvalue"].values[0]

        # p > 0.05 means no autocorrelation (good)
        passed = p_value > THRESHOLDS["ljung_box_p"]

        if passed:
            interpretation = f"No significant autocorrelation at lag {lags}"
        else:
            interpretation = f"Significant autocorrelation detected at lag {lags}"

        return {
            "test": "Ljung-Box",
            "statistic": round(stat, 4),
            "p_value": round(p_value, 4),
            "lags": lags,
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(p_value, "ljung_box_p"),
        }
    except ImportError:
        return {
            "test": "Ljung-Box",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": "statsmodels not installed",
            "traffic_light": get_traffic_light(None, "ljung_box_p"),
        }
    except Exception as e:
        return {
            "test": "Ljung-Box",
            "statistic": None,
            "p_value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "ljung_box_p"),
        }


# =============================================================================
# CORRELATION TESTS
# =============================================================================


def test_pearson_correlation(
    series1: pd.Series,
    series2: pd.Series,
) -> Dict[str, Any]:
    """
    Pearson correlation coefficient test.

    Measures linear relationship between two variables.

    Parameters
    ----------
    series1 : pd.Series
        First variable
    series2 : pd.Series
        Second variable

    Returns
    -------
    dict
        Correlation coefficient, p-value, interpretation
    """
    # Align and clean
    df = pd.DataFrame({"x": series1, "y": series2}).dropna()

    if len(df) < 3:
        return {
            "test": "Pearson Correlation",
            "r": None,
            "r_squared": None,
            "p_value": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 3)",
            "traffic_light": get_traffic_light(None, "correlation"),
        }

    try:
        r, p_value = stats.pearsonr(df["x"], df["y"])
        r_squared = r**2

        # Interpret strength
        abs_r = abs(r)
        if abs_r > THRESHOLDS["correlation_strong"]:
            strength = "Strong"
        elif abs_r > THRESHOLDS["correlation_moderate"]:
            strength = "Moderate"
        elif abs_r > THRESHOLDS["correlation_weak"]:
            strength = "Weak"
        else:
            strength = "Very weak"

        direction = "positive" if r > 0 else "negative"
        sig = "significant" if p_value < 0.05 else "not significant"

        interpretation = f"{strength} {direction} correlation ({sig})"

        return {
            "test": "Pearson Correlation",
            "r": round(r, 4),
            "r_squared": round(r_squared, 4),
            "p_value": round(p_value, 4),
            "pass": p_value < 0.05,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(r, "correlation"),
            "n": len(df),
        }
    except Exception as e:
        return {
            "test": "Pearson Correlation",
            "r": None,
            "r_squared": None,
            "p_value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "correlation"),
        }


def test_spearman_correlation(
    series1: pd.Series,
    series2: pd.Series,
) -> Dict[str, Any]:
    """
    Spearman rank correlation coefficient test.

    Measures monotonic relationship (doesn't assume linearity).

    Parameters
    ----------
    series1 : pd.Series
        First variable
    series2 : pd.Series
        Second variable

    Returns
    -------
    dict
        Correlation coefficient, p-value, interpretation
    """
    df = pd.DataFrame({"x": series1, "y": series2}).dropna()

    if len(df) < 3:
        return {
            "test": "Spearman Correlation",
            "rho": None,
            "p_value": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 3)",
            "traffic_light": get_traffic_light(None, "correlation"),
        }

    try:
        rho, p_value = stats.spearmanr(df["x"], df["y"])

        abs_rho = abs(rho)
        if abs_rho > THRESHOLDS["correlation_strong"]:
            strength = "Strong"
        elif abs_rho > THRESHOLDS["correlation_moderate"]:
            strength = "Moderate"
        elif abs_rho > THRESHOLDS["correlation_weak"]:
            strength = "Weak"
        else:
            strength = "Very weak"

        direction = "positive" if rho > 0 else "negative"
        sig = "significant" if p_value < 0.05 else "not significant"

        interpretation = f"{strength} {direction} monotonic relationship ({sig})"

        return {
            "test": "Spearman Correlation",
            "rho": round(rho, 4),
            "p_value": round(p_value, 4),
            "pass": p_value < 0.05,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(rho, "correlation"),
            "n": len(df),
        }
    except Exception as e:
        return {
            "test": "Spearman Correlation",
            "rho": None,
            "p_value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "correlation"),
        }


# =============================================================================
# GRANGER CAUSALITY
# =============================================================================


def test_granger_causality(
    series_cause: pd.Series,
    series_effect: pd.Series,
    maxlag: int = 4,
) -> Dict[str, Any]:
    """
    Granger causality test.

    Tests whether past values of X help predict Y beyond past values of Y alone.
    Note: This is predictive causality, not true causality.

    H0: X does not Granger-cause Y
    H1: X Granger-causes Y

    Parameters
    ----------
    series_cause : pd.Series
        Potential cause variable (X)
    series_effect : pd.Series
        Effect variable (Y)
    maxlag : int
        Maximum lag to test

    Returns
    -------
    dict
        Test results for each lag
    """
    df = pd.DataFrame({"cause": series_cause, "effect": series_effect}).dropna()

    if len(df) < maxlag * 3:
        return {
            "test": "Granger Causality",
            "results": None,
            "best_lag": None,
            "min_p_value": None,
            "pass": None,
            "interpretation": f"Insufficient data (need at least {maxlag * 3} observations)",
            "traffic_light": get_traffic_light(None, "granger_p"),
        }

    try:
        from statsmodels.tsa.stattools import grangercausalitytests

        # Run test (verbose=False to suppress output)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            results = grangercausalitytests(
                df[["effect", "cause"]],  # Note: effect first, then cause
                **_granger_call_kwargs(grangercausalitytests, maxlag=maxlag),
            )

        # Extract results
        lag_results = {}
        min_p = 1.0
        best_lag = 1

        for lag in range(1, maxlag + 1):
            f_stat = results[lag][0]["ssr_ftest"][0]
            p_value = results[lag][0]["ssr_ftest"][1]
            lag_results[lag] = {
                "f_stat": round(f_stat, 4),
                "p_value": round(p_value, 4),
            }
            if p_value < min_p:
                min_p = p_value
                best_lag = lag

        passed = min_p < THRESHOLDS["granger_p"]

        if passed:
            interpretation = f"X Granger-causes Y (best at lag {best_lag})"
        else:
            interpretation = "No Granger causality detected"

        return {
            "test": "Granger Causality",
            "results": lag_results,
            "best_lag": best_lag,
            "min_p_value": round(min_p, 4),
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(min_p, "granger_p"),
        }
    except ImportError:
        return {
            "test": "Granger Causality",
            "results": None,
            "pass": None,
            "interpretation": "statsmodels not installed",
            "traffic_light": get_traffic_light(None, "granger_p"),
        }
    except Exception as e:
        return {
            "test": "Granger Causality",
            "results": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "granger_p"),
        }


# =============================================================================
# VIF (VARIANCE INFLATION FACTOR)
# =============================================================================


def test_vif(
    df: pd.DataFrame,
    feature_col: str,
    other_features: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Calculate Variance Inflation Factor for a feature.

    VIF measures multicollinearity - how much the variance of a coefficient
    is inflated due to correlation with other predictors.

    Parameters
    ----------
    df : pd.DataFrame
        Data with features
    feature_col : str
        Feature to calculate VIF for
    other_features : list, optional
        Other features to use. If None, uses all numeric columns.

    Returns
    -------
    dict
        VIF value and interpretation
    """
    if feature_col not in df.columns:
        return {
            "test": "VIF",
            "feature": feature_col,
            "vif": None,
            "pass": None,
            "interpretation": f"Feature {feature_col} not found",
            "traffic_light": get_traffic_light(None, "vif"),
        }

    # Get numeric features
    if other_features is None:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        other_features = [c for c in numeric_cols if c != feature_col]

    if len(other_features) < 1:
        return {
            "test": "VIF",
            "feature": feature_col,
            "vif": None,
            "pass": None,
            "interpretation": "Need at least 2 features for VIF",
            "traffic_light": get_traffic_light(None, "vif"),
        }

    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor
        import statsmodels.api as sm

        # Prepare data
        features = [feature_col] + other_features
        X = df[features].dropna()

        if len(X) < len(features) + 1:
            return {
                "test": "VIF",
                "feature": feature_col,
                "vif": None,
                "pass": None,
                "interpretation": "Insufficient data for VIF calculation",
                "traffic_light": get_traffic_light(None, "vif"),
            }

        # Add constant
        X_with_const = sm.add_constant(X)

        # Find index of feature (accounting for constant)
        feature_idx = list(X_with_const.columns).index(feature_col)

        vif = variance_inflation_factor(X_with_const.values, feature_idx)

        if vif < THRESHOLDS["vif_low"]:
            interpretation = "Low multicollinearity (acceptable)"
            passed = True
        elif vif < THRESHOLDS["vif_high"]:
            interpretation = "Moderate multicollinearity (caution)"
            passed = True
        else:
            interpretation = "High multicollinearity (problematic)"
            passed = False

        return {
            "test": "VIF",
            "feature": feature_col,
            "vif": round(vif, 2),
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(vif, "vif"),
        }
    except ImportError:
        return {
            "test": "VIF",
            "feature": feature_col,
            "vif": None,
            "pass": None,
            "interpretation": "statsmodels not installed",
            "traffic_light": get_traffic_light(None, "vif"),
        }
    except Exception as e:
        return {
            "test": "VIF",
            "feature": feature_col,
            "vif": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "vif"),
        }


def calculate_all_vif(
    df: pd.DataFrame,
    features: Optional[List[str]] = None,
) -> pd.DataFrame:
    """
    Calculate VIF for all features.

    Parameters
    ----------
    df : pd.DataFrame
        Data with features
    features : list, optional
        Features to calculate VIF for. If None, uses all numeric.

    Returns
    -------
    pd.DataFrame
        DataFrame with feature, vif, and interpretation columns
    """
    if features is None:
        features = df.select_dtypes(include=[np.number]).columns.tolist()

    if len(features) < 2:
        return pd.DataFrame(
            {
                "feature": [],
                "vif": [],
                "interpretation": [],
                "color": [],
            }
        )

    results = []
    for feature in features:
        others = [f for f in features if f != feature]
        result = test_vif(df, feature, others)
        results.append(
            {
                "feature": feature,
                "vif": result.get("vif"),
                "interpretation": result.get("interpretation"),
                "color": result.get("traffic_light", {}).get("color", "gray"),
            }
        )

    return pd.DataFrame(results)


# =============================================================================
# HETEROSCEDASTICITY (BREUSCH-PAGAN)
# =============================================================================


def test_breusch_pagan(
    residuals: Union[pd.Series, np.ndarray],
    fitted: Union[pd.Series, np.ndarray],
) -> Dict[str, Any]:
    """
    Breusch-Pagan test for heteroscedasticity.

    H0: Homoscedasticity (constant variance)
    H1: Heteroscedasticity (non-constant variance)

    Parameters
    ----------
    residuals : array-like
        Model residuals
    fitted : array-like
        Fitted values

    Returns
    -------
    dict
        Test results
    """
    residuals = np.array(residuals, dtype=float)
    fitted = np.array(fitted, dtype=float)

    # Remove NaNs
    mask = ~(np.isnan(residuals) | np.isnan(fitted))
    residuals = residuals[mask]
    fitted = fitted[mask]

    if len(residuals) < 5:
        return {
            "test": "Breusch-Pagan",
            "lm_stat": None,
            "lm_p_value": None,
            "f_stat": None,
            "f_p_value": None,
            "pass": None,
            "interpretation": "Insufficient data (n < 5)",
            "traffic_light": get_traffic_light(None, "breusch_pagan_p"),
        }

    try:
        from statsmodels.stats.diagnostic import het_breuschpagan
        import statsmodels.api as sm

        X = sm.add_constant(fitted)
        lm_stat, lm_pvalue, f_stat, f_pvalue = het_breuschpagan(residuals, X)

        # p > 0.05 means homoscedastic (good)
        passed = lm_pvalue > THRESHOLDS["breusch_pagan_p"]

        if passed:
            interpretation = "Homoscedastic (constant variance)"
        else:
            interpretation = "Heteroscedastic (non-constant variance)"

        return {
            "test": "Breusch-Pagan",
            "lm_stat": round(lm_stat, 4),
            "lm_p_value": round(lm_pvalue, 4),
            "f_stat": round(f_stat, 4),
            "f_p_value": round(f_pvalue, 4),
            "pass": passed,
            "interpretation": interpretation,
            "traffic_light": get_traffic_light(lm_pvalue, "breusch_pagan_p"),
        }
    except ImportError:
        return {
            "test": "Breusch-Pagan",
            "lm_stat": None,
            "lm_p_value": None,
            "pass": None,
            "interpretation": "statsmodels not installed",
            "traffic_light": get_traffic_light(None, "breusch_pagan_p"),
        }
    except Exception as e:
        return {
            "test": "Breusch-Pagan",
            "lm_stat": None,
            "lm_p_value": None,
            "pass": None,
            "interpretation": f"Error: {str(e)}",
            "traffic_light": get_traffic_light(None, "breusch_pagan_p"),
        }


# =============================================================================
# COMPREHENSIVE TEST RUNNER
# =============================================================================


def run_statistical_tests(
    df: pd.DataFrame,
    feature_col: str,
    target_col: Optional[str] = None,
    test_categories: Optional[List[str]] = None,
    max_lags: int = 12,
) -> Dict[str, Dict[str, Any]]:
    """
    Run comprehensive statistical tests on a feature.

    Parameters
    ----------
    df : pd.DataFrame
        Data containing the feature
    feature_col : str
        Feature column to test
    target_col : str, optional
        Target variable for bivariate tests
    test_categories : list, optional
        Categories to run: 'distribution', 'stationarity',
        'autocorrelation', 'relationship', 'multicollinearity'
        If None, runs all applicable tests.
    max_lags : int
        Maximum lags for time series tests

    Returns
    -------
    dict
        Nested dict with category -> test -> results
    """
    if test_categories is None:
        test_categories = ["distribution", "stationarity", "autocorrelation"]
        if target_col is not None:
            test_categories.extend(["relationship"])

    results = {}
    series = df[feature_col] if feature_col in df.columns else None

    if series is None:
        return {"error": f"Column {feature_col} not found"}

    # Distribution tests
    if "distribution" in test_categories:
        results["distribution"] = {
            "shapiro_wilk": test_shapiro_wilk(series),
            "skewness": test_skewness(series),
            "kurtosis": test_kurtosis(series),
        }

    # Stationarity tests
    if "stationarity" in test_categories:
        results["stationarity"] = {
            "adf": test_adf(series),
            "kpss": test_kpss(series),
        }

    # Autocorrelation tests
    if "autocorrelation" in test_categories:
        results["autocorrelation"] = {
            "ljung_box": test_ljung_box(series, lags=min(max_lags, len(series) // 4)),
        }

    # Relationship tests (require target)
    if "relationship" in test_categories and target_col is not None:
        target_series = df[target_col] if target_col in df.columns else None
        if target_series is not None:
            results["relationship"] = {
                "pearson": test_pearson_correlation(series, target_series),
                "spearman": test_spearman_correlation(series, target_series),
                "granger": test_granger_causality(
                    series, target_series, maxlag=min(4, len(series) // 10)
                ),
            }

    # Multicollinearity (VIF)
    if "multicollinearity" in test_categories:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if feature_col in numeric_cols and len(numeric_cols) > 1:
            results["multicollinearity"] = {
                "vif": test_vif(df, feature_col),
            }

    return results


def format_test_results_for_display(
    results: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Format test results for dashboard display.

    Parameters
    ----------
    results : dict
        Results from run_statistical_tests

    Returns
    -------
    list
        List of dicts ready for DataTable or display
    """
    rows = []

    for category, tests in results.items():
        if category == "error":
            continue

        for test_name, test_result in tests.items():
            if test_result is None:
                continue

            traffic = test_result.get("traffic_light", {})

            # Get the main statistic
            if "statistic" in test_result:
                stat_val = test_result["statistic"]
            elif "r" in test_result:
                stat_val = test_result["r"]
            elif "rho" in test_result:
                stat_val = test_result["rho"]
            elif "vif" in test_result:
                stat_val = test_result["vif"]
            elif "value" in test_result:
                stat_val = test_result["value"]
            else:
                stat_val = None

            row = {
                "category": category.title(),
                "test": test_result.get("test", test_name),
                "statistic": stat_val,
                "p_value": test_result.get("p_value", test_result.get("lm_p_value")),
                "result": traffic.get("icon", "⚪"),
                "interpretation": test_result.get("interpretation", ""),
                "color": traffic.get("color", "gray"),
            }
            rows.append(row)

    return rows
