"""
Performance metrics for model evaluation

Provides tidymodels-style metric functions that return standardized DataFrames.
Includes time series metrics, residual diagnostics, and classification/regression metrics.
"""

import sys
import warnings
import re
from typing import Callable, Optional, Sequence
import pandas as pd
import numpy as np
from scipy import stats

from .directions import register_metric_direction

# Module-level dedup set for the "metric_set invoked without train while it
# contains a requires_train metric" warning. The evaluate pipelines (tune,
# workflowsets, backtests) call a metric set once per CV fold / per group, so a
# per-call ``warnings.warn`` would emit the same train-less-misuse warning dozens
# of times and get filtered down to a single muffled line by Python's default
# "once per location" warning policy — making genuine misuse easy to miss. We
# dedup on the metric name so the warning fires exactly once per train-requiring
# metric per process, keeping train-less misuse loud without being spammy.
_TRAINLESS_METRIC_WARNED: set = set()


def reset_trainless_metric_warnings() -> None:
    """Clear the module-level train-less metric_set warning dedup cache.

    Primarily for tests that need to assert the warning fires (it is emitted at
    most once per train-requiring metric per process otherwise).
    """
    _TRAINLESS_METRIC_WARNED.clear()


# ============================================================================
# Helper Functions
# ============================================================================


def _safe_isnan(arr):
    """
    Safely check for NaN values, handling both numeric and non-numeric arrays.

    Args:
        arr: NumPy array or array-like

    Returns:
        Boolean array indicating NaN values
    """
    # For object/string arrays, go directly to pd.isna which handles them properly
    if hasattr(arr, "dtype") and arr.dtype == object:
        return pd.isna(arr)
    try:
        # Try numeric isnan first
        return np.isnan(arr)
    except (TypeError, ValueError):
        # For non-numeric types, use pandas isna
        return pd.isna(arr)


def _warn_dropped(n_dropped, n_total, reason="NaN", depth=1):
    """Warn (UserWarning) that rows were silently excluded from a metric."""
    if n_dropped > 0:
        name = sys._getframe(depth).f_code.co_name
        warnings.warn(
            f"{name}: dropped {int(n_dropped)} of {int(n_total)} rows with {reason}; "
            f"the metric was computed on the remaining rows.",
            UserWarning,
            stacklevel=depth + 2,
        )


def _valid_mask(*arrays):
    """Boolean mask of rows with no NaN in any array; warns when rows are dropped."""
    nan = _safe_isnan(arrays[0])
    for arr in arrays[1:]:
        nan = nan | _safe_isnan(arr)
    _warn_dropped(int(np.sum(nan)), len(nan), depth=2)
    return ~nan


def _exclude_equivocal(truth, estimate):
    """Drop rows predicted as the equivocal class.

    The label is removed only when it is present. The count is stamped on
    the metric frame as ``attrs['n_equivocal']`` by ``_class_frame``.
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)
    if estimate_arr.size == 0:
        return truth_arr, estimate_arr, 0
    labels = pd.Series(np.asarray(estimate_arr).ravel()).map(
        lambda value: "" if pd.isna(value) else str(value)
    )
    equivocal = labels.eq("equivocal").to_numpy()
    n_equivocal = int(equivocal.sum())
    if n_equivocal == 0:
        return truth_arr, estimate_arr, 0
    keep = ~equivocal
    return truth_arr[keep], estimate_arr[keep], n_equivocal


def _class_frame(metric, value, n_equivocal):
    frame = pd.DataFrame({"metric": [metric], "value": [value]})
    if n_equivocal:
        frame.attrs["n_equivocal"] = int(n_equivocal)
    return frame


# ============================================================================
# Time Series Metrics (Priority)
# ============================================================================


def rmse(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Root mean squared error.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1, 2, 3, 4, 5])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> rmse(truth, estimate)
           metric     value
        0    rmse  0.141421
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        mse = np.mean((truth_clean - estimate_clean) ** 2)
        value = np.sqrt(mse)

    return pd.DataFrame({"metric": ["rmse"], "value": [value]})


def mse(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Mean squared error.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> mse(pd.Series([1.0, 2.0, 3.0, 4.0]), pd.Series([1.5, 2.0, 2.0, 6.0]))
          metric   value
        0    mse  1.3125
    """
    truth_arr = np.asarray(truth, dtype=float)
    estimate_arr = np.asarray(estimate, dtype=float)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        value = float(np.mean((truth_clean - estimate_clean) ** 2))

    return pd.DataFrame({"metric": ["mse"], "value": [value]})


def _gini_raw(truth: np.ndarray, order_by: np.ndarray) -> float:
    """Unnormalised Gini of ``truth`` ranked by ``order_by`` (descending, stable)."""
    n = len(truth)
    order = np.lexsort((np.arange(n), -order_by))
    accum = np.cumsum(truth[order]) / np.sum(truth)
    null = np.arange(1, n + 1) / n
    return float(np.sum(accum - null) / n)


def gini(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Normalized Gini coefficient for regression (auditor ``score_gini`` semantics).

    Observations are sorted by ``estimate`` in decreasing order (ties keep
    input order). The raw Gini is the mean gap between the cumulative share of
    ``truth`` captured and the uniform share ``i/n``. The result is the raw
    Gini divided by the raw Gini of ``truth`` sorted by itself, so a perfect
    ranking scores 1, a random ranking about 0 and a reversed ranking -1. Only
    the ordering of ``estimate`` matters, so the metric is invariant to monotone
    increasing transforms of the predictions.

    Args:
        truth: Actual values (should be non-negative with a positive sum, e.g.
            losses or counts, for the cumulative-share reading to hold)
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> gini(pd.Series([1, 2, 3, 4]), pd.Series([0.1, 0.4, 0.3, 0.9]))
          metric  value
        0   gini    0.8
    """
    truth_arr = np.asarray(truth, dtype=float)
    estimate_arr = np.asarray(estimate, dtype=float)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    value = np.nan
    if len(truth_clean) < 2 or np.sum(truth_clean) == 0:
        warnings.warn(
            "gini: needs at least 2 rows and a non-zero truth total; returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        best = _gini_raw(truth_clean, truth_clean)
        if best == 0 or not np.isfinite(best):
            warnings.warn(
                "gini: truth has no spread (perfect-ranking Gini is zero), so the "
                "normalized Gini is undefined; returning NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            value = _gini_raw(truth_clean, estimate_clean) / best

    return pd.DataFrame({"metric": ["gini"], "value": [value]})


register_metric_direction("mse", "minimize")
register_metric_direction("gini", "maximize")


def mae(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Mean absolute error.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1, 2, 3, 4, 5])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> mae(truth, estimate)
          metric  value
        0    mae    0.16
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        value = np.mean(np.abs(truth_clean - estimate_clean))

    return pd.DataFrame({"metric": ["mae"], "value": [value]})


def mape(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Mean absolute percentage error.

    Note: MAPE is undefined when truth contains zeros. Zero-actual policy: rows
    with ``truth == 0`` are EXCLUDED from the mean (not scored as inf or 0), and a
    ``UserWarning`` reporting how many rows were dropped for "zero actual values"
    is emitted. NaN rows are dropped the same way with their own warning. If every
    row is excluded the value is NaN. Use ``smape`` or ``wape`` when zeros are
    expected.

    Args:
        truth: Actual values (should not contain zeros)
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value (percentage, 0-100)

    Examples:
        >>> truth = pd.Series([10, 20, 30, 40, 50])
        >>> estimate = pd.Series([11, 22, 29, 41, 48])
        >>> mape(truth, estimate)
          metric  value
        0   mape    5.5
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    # Remove NaN values and zeros in truth
    nan_mask = _safe_isnan(truth_arr) | _safe_isnan(estimate_arr)
    zero_mask = ~nan_mask & (truth_arr == 0)
    _warn_dropped(int(nan_mask.sum()), len(nan_mask))
    _warn_dropped(int(zero_mask.sum()), len(nan_mask), reason="zero actual values")
    mask = ~nan_mask & (truth_arr != 0)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        value = np.mean(np.abs((truth_clean - estimate_clean) / truth_clean)) * 100

    return pd.DataFrame({"metric": ["mape"], "value": [value]})


def smape(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Symmetric mean absolute percentage error.

    SMAPE is bounded between 0 and 200, and handles zeros better than MAPE.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value (percentage, 0-200)

    Examples:
        >>> truth = pd.Series([10, 20, 30, 40, 50])
        >>> estimate = pd.Series([11, 22, 29, 41, 48])
        >>> smape(truth, estimate)
          metric     value
        0  smape  5.797643
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        numerator = np.abs(truth_clean - estimate_clean)
        denominator = (np.abs(truth_clean) + np.abs(estimate_clean)) / 2
        # Guard against floating-point near-zero edge cases
        denominator = np.where(denominator < 1e-15, 1e-15, denominator)

        value = np.mean(numerator / denominator) * 100

    return pd.DataFrame({"metric": ["smape"], "value": [value]})


def mase(
    truth: pd.Series, estimate: pd.Series, train: Optional[pd.Series] = None, m: int = 1, **kwargs
) -> pd.DataFrame:
    """
    Mean absolute scaled error.

    MASE scales MAE by the naive forecast MAE on the training data.
    Requires training data to compute the scaling factor.

    Args:
        truth: Actual values (test data)
        estimate: Predicted values (test data)
        train: Training data for computing scaling factor (required)
        m: Seasonal period for naive forecast (default: 1 for non-seasonal)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> train = pd.Series([10, 12, 11, 13, 12, 14])
        >>> truth = pd.Series([15, 16, 17])
        >>> estimate = pd.Series([15.5, 15.8, 16.9])
        >>> mase(truth, estimate, train=train)
          metric  value
        0   mase    0.5
    """
    if train is None:
        raise ValueError("MASE requires training data via 'train' parameter")

    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)
    train_arr = np.asarray(train)

    # Drop NaNs from the training series before computing the naive scaling
    # factor — fold training outcomes may carry NaN (e.g. lag/diff warm-up).
    train_arr = train_arr[~_safe_isnan(train_arr)]

    # Remove NaN values from test data
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    # Compute MAE on test data
    if len(truth_clean) == 0:
        value = np.nan
    else:
        test_mae = np.mean(np.abs(truth_clean - estimate_clean))

        # Compute naive forecast MAE on training data
        # Naive forecast: y_t+m = y_t
        if m <= 0 or len(train_arr) <= m:
            # Degenerate seasonal period (m<=0 would make train_arr[:-m] wrap
            # instead of shrinking, e.g. m=0 -> train_arr[:-0] == train_arr[:0])
            # or not enough training data for the naive difference.
            value = np.nan
        else:
            naive_errors = np.abs(train_arr[m:] - train_arr[:-m])
            naive_mae = np.mean(naive_errors)

            if naive_mae == 0:
                value = np.nan  # Cannot scale by zero
            else:
                value = test_mae / naive_mae

    return pd.DataFrame({"metric": ["mase"], "value": [value]})


# Tag MASE as requiring a training series so ``metric_set`` can thread it
# through (or skip+warn when no train series is available) rather than crash.
mase.requires_train = True
# Parameter names this metric uses for the training series and seasonal period.
mase.train_param = "train"
mase.seasonal_param = "m"


def r_squared(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Coefficient of determination (R²).

    Standard R² using total sum of squares.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1, 2, 3, 4, 5])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> r_squared(truth, estimate)
              metric     value
        0  r_squared  0.989796
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        ss_res = np.sum((truth_clean - estimate_clean) ** 2)
        ss_tot = np.sum((truth_clean - np.mean(truth_clean)) ** 2)

        if ss_tot == 0:
            value = np.nan
        else:
            value = 1 - (ss_res / ss_tot)

    return pd.DataFrame({"metric": ["r_squared"], "value": [value]})


def rsq_trad(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Traditional R² (squared correlation).

    Computes R² as the square of the correlation between truth and estimate.
    Always non-negative, unlike standard R².

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1, 2, 3, 4, 5])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> rsq_trad(truth, estimate)
            metric     value
        0  rsq_trad  0.994898
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) < 2:
        value = np.nan
    elif np.std(truth_clean) == 0 or np.std(estimate_clean) == 0:
        # Zero-variance series make the correlation undefined (division by a
        # zero std inside np.corrcoef). Short-circuit to NaN instead of
        # letting numpy raise its own uncontrolled RuntimeWarning, matching
        # the guarded-NaN idiom r_squared() uses for its ss_tot == 0 case.
        value = np.nan
    else:
        corr = np.corrcoef(truth_clean, estimate_clean)[0, 1]
        value = corr**2

    return pd.DataFrame({"metric": ["rsq_trad"], "value": [value]})


# ============================================================================
# Residual Diagnostic Tests (Time Series)
# ============================================================================


def durbin_watson(residuals: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Durbin-Watson test statistic for autocorrelation.

    Tests for first-order autocorrelation in residuals.
    Values range from 0 to 4, with 2 indicating no autocorrelation.

    Args:
        residuals: Model residuals
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> residuals = pd.Series([0.1, -0.2, 0.15, -0.1, 0.05])
        >>> durbin_watson(residuals)
                 metric  value
        0  durbin_watson    2.5
    """
    from statsmodels.stats.stattools import durbin_watson as dw_test

    residuals_arr = np.asarray(residuals)

    # Remove NaN values
    residuals_clean = residuals_arr[~_safe_isnan(residuals_arr)]

    if len(residuals_clean) < 2:
        value = np.nan
    else:
        value = dw_test(residuals_clean)

    return pd.DataFrame({"metric": ["durbin_watson"], "value": [value]})


def ljung_box(residuals: pd.Series, lags: int = 10, **kwargs) -> pd.DataFrame:
    """
    Ljung-Box test for autocorrelation.

    Tests for autocorrelation in residuals up to specified lag.
    Returns both test statistic and p-value.

    Args:
        residuals: Model residuals
        lags: Number of lags to test (default: 10)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value
        Two rows: ljung_box_stat and ljung_box_p

    Examples:
        >>> residuals = pd.Series([0.1, -0.2, 0.15, -0.1, 0.05])
        >>> ljung_box(residuals, lags=2)
                 metric     value
        0  ljung_box_stat  0.454545
        1    ljung_box_p  0.797089
    """
    from statsmodels.stats.diagnostic import acorr_ljungbox

    residuals_arr = np.asarray(residuals, dtype=float)

    # Remove NaN values
    residuals_clean = residuals_arr[~_safe_isnan(residuals_arr)]

    stat_value = np.nan
    p_value = np.nan
    if len(residuals_clean) <= lags:
        warnings.warn(
            f"ljung_box: {len(residuals_clean)} non-missing residuals is not more than "
            f"lags={lags}; returning NaN.",
            UserWarning,
            stacklevel=2,
        )
    else:
        try:
            # statsmodels 0.14 defaults ``return_df=True`` and 0.15 removed the
            # flag (always a DataFrame); older releases returned a tuple. Never
            # pass ``return_df`` and normalise every shape here.
            result = acorr_ljungbox(residuals_clean, lags=[lags])
            if isinstance(result, pd.DataFrame):
                stat_value = float(result["lb_stat"].iloc[-1])
                p_value = float(result["lb_pvalue"].iloc[-1])
            else:
                stat_value = float(np.atleast_1d(result[0])[-1])
                p_value = float(np.atleast_1d(result[1])[-1])
        except Exception as exc:  # genuine numerical failure — surface it
            warnings.warn(
                f"ljung_box: statsmodels acorr_ljungbox failed ({exc!r}); returning NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
            stat_value = np.nan
            p_value = np.nan
        else:
            if not (np.isfinite(stat_value) and np.isfinite(p_value)):
                warnings.warn(
                    "ljung_box: test statistic is not finite (residuals are constant "
                    "or degenerate); returning NaN.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                stat_value = np.nan
                p_value = np.nan

    return pd.DataFrame(
        {"metric": ["ljung_box_stat", "ljung_box_p"], "value": [stat_value, p_value]}
    )


def runs_test(residuals: pd.Series, estimate: Optional[pd.Series] = None, **kwargs) -> pd.DataFrame:
    """
    Wald-Wolfowitz runs test for randomness of residual signs.

    Residuals are reduced to their signs (exact zeros are dropped). Under the
    null of independent signs, the number of runs ``R`` has mean
    ``2*n1*n2/n + 1`` and variance ``2*n1*n2*(2*n1*n2 - n) / (n**2 * (n - 1))``.
    The statistic is the normal approximation ``z = (R - mean) / sd`` and the
    p-value is two-sided. ``z > 0`` means too many runs (sign alternation,
    negative autocorrelation); ``z < 0`` means too few runs (clustered signs,
    positive autocorrelation or a systematic bias pattern).

    Args:
        residuals: Model residuals. When ``estimate`` is also given (as in
            ``metric_set(...)(truth, estimate)``), this is the truth and the
            residuals are ``residuals - estimate``.
        estimate: Optional predictions; see ``residuals``.
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value
        Two rows: runs_test_stat (z) and runs_test_p (two-sided p-value)

    Note:
        This is a diagnostic, not a ranking metric: neither row has a
        larger-is-better or smaller-is-better order (``z`` is best near 0).
        The function carries ``rankable = False`` and ``output_metrics``
        attributes and no ``direction``; do not rank workflows by it.

    Examples:
        >>> runs_test(pd.Series([1.0, -1.0] * 30))
                   metric      value
        0  runs_test_stat   7.552...
        1     runs_test_p   4.27e-14
    """
    from scipy.stats import norm

    resid = np.asarray(residuals, dtype=float)
    if estimate is not None:
        est = np.asarray(estimate, dtype=float)
        mask = _valid_mask(resid, est)
        resid = resid[mask] - est[mask]
    else:
        resid = resid[_valid_mask(resid)]

    signs = np.sign(resid)
    signs = signs[signs != 0]
    n1 = int(np.sum(signs > 0))
    n2 = int(np.sum(signs < 0))
    n = n1 + n2

    stat_value = np.nan
    p_value = np.nan
    if n1 == 0 or n2 == 0 or n < 2:
        warnings.warn(
            f"runs_test: needs both positive and negative residuals (got {n1} positive, "
            f"{n2} negative); returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
        mean = 2.0 * n1 * n2 / n + 1.0
        var = 2.0 * n1 * n2 * (2.0 * n1 * n2 - n) / (n**2 * (n - 1.0))
        if var <= 0:
            warnings.warn(
                "runs_test: runs variance is zero for these sign counts; returning NaN.",
                RuntimeWarning,
                stacklevel=2,
            )
        else:
            stat_value = (runs - mean) / np.sqrt(var)
            p_value = float(2.0 * norm.sf(abs(stat_value)))

    return pd.DataFrame(
        {"metric": ["runs_test_stat", "runs_test_p"], "value": [stat_value, p_value]}
    )


# runs_test is a two-row diagnostic (a z statistic best near 0 and a p-value),
# not a single score with a "larger/smaller is better" order. Declare that so
# registries and rankers can refuse to rank by it instead of guessing a
# direction. ``direction`` stays unset on purpose.
runs_test.rankable = False
runs_test.output_metrics = ("runs_test_stat", "runs_test_p")
ljung_box.rankable = False
ljung_box.output_metrics = ("ljung_box_stat", "ljung_box_p")


def shapiro_wilk(residuals: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Shapiro-Wilk test for normality of residuals.

    Tests whether residuals are normally distributed.
    Returns both test statistic and p-value.

    Args:
        residuals: Model residuals
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value
        Two rows: shapiro_wilk_stat and shapiro_wilk_p

    Examples:
        >>> residuals = pd.Series(np.random.normal(0, 1, 100))
        >>> shapiro_wilk(residuals)
                    metric     value
        0  shapiro_wilk_stat  0.989012
        1    shapiro_wilk_p  0.543210
    """
    residuals_arr = np.asarray(residuals)

    # Remove NaN values
    residuals_clean = residuals_arr[~_safe_isnan(residuals_arr)]

    if len(residuals_clean) < 3:
        stat_value = np.nan
        p_value = np.nan
    else:
        try:
            stat_value, p_value = stats.shapiro(residuals_clean)
        except Exception:
            stat_value = np.nan
            p_value = np.nan

    return pd.DataFrame(
        {"metric": ["shapiro_wilk_stat", "shapiro_wilk_p"], "value": [stat_value, p_value]}
    )


def adf_test(series: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Augmented Dickey-Fuller test for stationarity.

    Tests the null hypothesis that a unit root is present (non-stationary).
    Returns test statistic and p-value.

    Args:
        series: Time series to test
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value
        Two rows: adf_stat and adf_p

    Examples:
        >>> series = pd.Series(np.cumsum(np.random.randn(100)))
        >>> adf_test(series)
               metric     value
        0    adf_stat -1.234567
        1      adf_p  0.654321
    """
    from statsmodels.tsa.stattools import adfuller

    series_arr = np.asarray(series)

    # Remove NaN values
    series_clean = series_arr[~_safe_isnan(series_arr)]

    if len(series_clean) < 12:  # ADF requires minimum data
        stat_value = np.nan
        p_value = np.nan
    else:
        try:
            result = adfuller(series_clean)
            stat_value = result[0]
            p_value = result[1]
        except Exception:
            stat_value = np.nan
            p_value = np.nan

    return pd.DataFrame({"metric": ["adf_stat", "adf_p"], "value": [stat_value, p_value]})


# shapiro_wilk and adf_test are diagnostic tests (statistic + p-value), not
# scores; like runs_test and ljung_box they must not be used to rank.
shapiro_wilk.rankable = False
shapiro_wilk.output_metrics = ("shapiro_wilk_stat", "shapiro_wilk_p")
adf_test.rankable = False
adf_test.output_metrics = ("adf_stat", "adf_p")


# ============================================================================
# Classification Metrics
# ============================================================================


def accuracy(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Classification accuracy.

    Proportion of correctly classified observations.

    Args:
        truth: True class labels
        estimate: Predicted class labels
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1])
        >>> estimate = pd.Series([0, 1, 0, 0, 1])
        >>> accuracy(truth, estimate)
            metric  value
        0  accuracy    0.8
    """
    truth_arr, estimate_arr, n_equivocal = _exclude_equivocal(truth, estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        value = np.mean(truth_clean == estimate_clean)

    return _class_frame("accuracy", value, n_equivocal)


def precision(truth: pd.Series, estimate: pd.Series, positive_class=1, **kwargs) -> pd.DataFrame:
    """
    Precision (positive predictive value).

    Proportion of positive predictions that are correct.

    Args:
        truth: True class labels
        estimate: Predicted class labels
        positive_class: Label for positive class (default: 1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1])
        >>> estimate = pd.Series([0, 1, 1, 0, 1])
        >>> precision(truth, estimate)
             metric     value
        0  precision  0.666667
    """
    from sklearn.metrics import precision_score

    truth_arr, estimate_arr, n_equivocal = _exclude_equivocal(truth, estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        try:
            value = precision_score(
                truth_clean, estimate_clean, pos_label=positive_class, zero_division=0
            )
        except Exception:
            value = np.nan

    return _class_frame("precision", value, n_equivocal)


def recall(truth: pd.Series, estimate: pd.Series, positive_class=1, **kwargs) -> pd.DataFrame:
    """
    Recall (sensitivity, true positive rate).

    Proportion of actual positives that are correctly predicted.

    Args:
        truth: True class labels
        estimate: Predicted class labels
        positive_class: Label for positive class (default: 1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1])
        >>> estimate = pd.Series([0, 1, 1, 0, 1])
        >>> recall(truth, estimate)
          metric     value
        0  recall  0.666667
    """
    from sklearn.metrics import recall_score

    truth_arr, estimate_arr, n_equivocal = _exclude_equivocal(truth, estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        try:
            value = recall_score(
                truth_clean, estimate_clean, pos_label=positive_class, zero_division=0
            )
        except Exception:
            value = np.nan

    return _class_frame("recall", value, n_equivocal)


def f_meas(
    truth: pd.Series, estimate: pd.Series, positive_class=1, beta: float = 1.0, **kwargs
) -> pd.DataFrame:
    """
    F-measure (F-score, F1 score).

    Harmonic mean of precision and recall.

    Args:
        truth: True class labels
        estimate: Predicted class labels
        positive_class: Label for positive class (default: 1)
        beta: Weight of recall vs precision (default: 1.0 for F1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1])
        >>> estimate = pd.Series([0, 1, 1, 0, 1])
        >>> f_meas(truth, estimate)
          metric     value
        0  f_meas  0.666667
    """
    from sklearn.metrics import fbeta_score

    truth_arr, estimate_arr, n_equivocal = _exclude_equivocal(truth, estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        try:
            value = fbeta_score(
                truth_clean, estimate_clean, beta=beta, pos_label=positive_class, zero_division=0
            )
        except Exception:
            value = np.nan

    return _class_frame("f_meas", value, n_equivocal)


def roc_auc(truth: pd.Series, estimate_prob: pd.Series, positive_class=1, **kwargs) -> pd.DataFrame:
    """
    Area under the ROC curve.

    Requires predicted probabilities (not class labels).

    Args:
        truth: True class labels
        estimate_prob: Predicted probabilities for positive class
        positive_class: Label for positive class (default: 1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1])
        >>> estimate_prob = pd.Series([0.1, 0.8, 0.3, 0.7, 0.9])
        >>> roc_auc(truth, estimate_prob)
          metric  value
        0  roc_auc    1.0
    """
    from sklearn.metrics import roc_auc_score

    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate_prob)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0 or len(np.unique(truth_clean)) < 2:
        value = np.nan
    else:
        try:
            # Convert truth to binary if needed
            truth_binary = (truth_clean == positive_class).astype(int)
            value = roc_auc_score(truth_binary, estimate_clean)
        except Exception:
            value = np.nan

    return pd.DataFrame({"metric": ["roc_auc"], "value": [value]})


def specificity(truth: pd.Series, estimate: pd.Series, positive_class=1, **kwargs) -> pd.DataFrame:
    """
    Specificity (true negative rate).

    Proportion of actual negatives that are correctly predicted.

    Args:
        truth: True class labels
        estimate: Predicted class labels
        positive_class: Label for positive class (default: 1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1, 0, 0])
        >>> estimate = pd.Series([0, 1, 1, 0, 1, 0, 0])
        >>> specificity(truth, estimate)
              metric  value
        0  specificity   0.75
    """
    truth_arr, estimate_arr, n_equivocal = _exclude_equivocal(truth, estimate)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        # True negatives / (True negatives + False positives)
        negatives = truth_clean != positive_class
        if not np.any(negatives):
            value = np.nan  # No negative samples
        else:
            tn = np.sum((truth_clean != positive_class) & (estimate_clean != positive_class))
            fp = np.sum((truth_clean != positive_class) & (estimate_clean == positive_class))
            value = tn / (tn + fp) if (tn + fp) > 0 else np.nan

    return _class_frame("specificity", value, n_equivocal)


def bal_accuracy(truth: pd.Series, estimate: pd.Series, positive_class=1, **kwargs) -> pd.DataFrame:
    """
    Balanced accuracy.

    Average of sensitivity (recall) and specificity.
    Useful for imbalanced datasets.

    Args:
        truth: True class labels
        estimate: Predicted class labels
        positive_class: Label for positive class (default: 1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1, 0, 0])
        >>> estimate = pd.Series([0, 1, 1, 0, 1, 0, 0])
        >>> bal_accuracy(truth, estimate)
              metric     value
        0  bal_accuracy  0.708333
    """
    from sklearn.metrics import balanced_accuracy_score

    truth_arr, estimate_arr, n_equivocal = _exclude_equivocal(truth, estimate)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        try:
            value = balanced_accuracy_score(truth_clean, estimate_clean)
        except Exception:
            value = np.nan

    return _class_frame("bal_accuracy", value, n_equivocal)


def mcc(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Matthews correlation coefficient.

    A balanced measure of binary classification quality that accounts
    for true/false positives and negatives. Returns a value between
    -1 (total disagreement) and +1 (perfect prediction).

    Args:
        truth: True class labels
        estimate: Predicted class labels
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1, 0, 0])
        >>> estimate = pd.Series([0, 1, 1, 0, 1, 0, 0])
        >>> mcc(truth, estimate)
          metric     value
        0    mcc  0.478091
    """
    from sklearn.metrics import matthews_corrcoef

    truth_arr, estimate_arr, n_equivocal = _exclude_equivocal(truth, estimate)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        try:
            value = matthews_corrcoef(truth_clean, estimate_clean)
        except Exception:
            value = np.nan

    return _class_frame("mcc", value, n_equivocal)


def log_loss(truth: pd.Series, estimate_prob: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Logarithmic loss (cross-entropy loss).

    Measures the performance of a classification model where the
    prediction input is a probability between 0 and 1. Lower is better.

    Args:
        truth: True class labels (binary: 0/1)
        estimate_prob: Predicted probabilities for positive class
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1])
        >>> estimate_prob = pd.Series([0.1, 0.8, 0.3, 0.7, 0.9])
        >>> log_loss(truth, estimate_prob)
            metric     value
        0  log_loss  0.217478
    """
    from sklearn.metrics import log_loss as sklearn_log_loss

    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate_prob)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0 or len(np.unique(truth_clean)) < 2:
        value = np.nan
    else:
        try:
            value = sklearn_log_loss(truth_clean, estimate_clean)
        except Exception:
            value = np.nan

    return pd.DataFrame({"metric": ["log_loss"], "value": [value]})


def brier_score(truth: pd.Series, estimate_prob: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Brier score.

    Mean squared difference between predicted probabilities and actual
    outcomes. Lower is better, ranges from 0 (perfect) to 1 (worst).

    Args:
        truth: True class labels (binary: 0/1)
        estimate_prob: Predicted probabilities for positive class
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([0, 1, 0, 1, 1])
        >>> estimate_prob = pd.Series([0.1, 0.8, 0.3, 0.7, 0.9])
        >>> brier_score(truth, estimate_prob)
              metric  value
        0  brier_score  0.068
    """
    from sklearn.metrics import brier_score_loss

    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate_prob)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        try:
            value = brier_score_loss(truth_clean, estimate_clean)
        except Exception:
            value = np.nan

    return pd.DataFrame({"metric": ["brier_score"], "value": [value]})


def expected_calibration_error(
    truth: pd.Series, estimate_prob: pd.Series, n_bins: int = 10, **kwargs
) -> pd.DataFrame:
    """Expected calibration error.

    Equal-width bins of the predicted probability. Each bin contributes
    ``|accuracy - confidence|`` weighted by its share of rows. Lower is better.

    Args:
        truth: Binary outcomes coded 0/1.
        estimate_prob: Predicted probabilities for the positive class.
        n_bins: Number of equal-width bins on ``[0, 1]`` (default 10).

    Returns:
        DataFrame with columns: metric, value
    """
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins < 1:
        raise ValueError("n_bins must be a positive integer")
    truth_arr = np.asarray(truth, dtype=float).ravel()
    prob = np.asarray(estimate_prob, dtype=float).ravel()
    mask = ~(np.isnan(truth_arr) | np.isnan(prob))
    truth_clean = truth_arr[mask]
    prob_clean = np.clip(prob[mask], 0.0, 1.0)
    if len(truth_clean) == 0:
        value = np.nan
    else:
        edges = np.linspace(0.0, 1.0, n_bins + 1)
        bins = np.digitize(prob_clean, edges[1:-1], right=False)
        total = float(len(prob_clean))
        error = 0.0
        for index in range(n_bins):
            selected = bins == index
            count = int(selected.sum())
            if count == 0:
                continue
            accuracy_bin = float(np.mean(truth_clean[selected]))
            confidence = float(np.mean(prob_clean[selected]))
            error += (count / total) * abs(accuracy_bin - confidence)
        value = error
    return pd.DataFrame({"metric": ["expected_calibration_error"], "value": [value]})


def adjusted_r_squared(
    truth: pd.Series, estimate: pd.Series, n_predictors: int = 1, **kwargs
) -> pd.DataFrame:
    """
    Adjusted R² (adjusted coefficient of determination).

    Adjusts R² for the number of predictors in the model.
    Penalizes adding predictors that don't improve the model.

    Args:
        truth: Actual values
        estimate: Predicted values
        n_predictors: Number of predictor variables in the model (default: 1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1, 2, 3, 4, 5])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> adjusted_r_squared(truth, estimate, n_predictors=2)
                    metric     value
        0  adjusted_r_squared  0.979592
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    n = len(truth_clean)
    p = n_predictors

    if n <= p + 1:
        value = np.nan
    else:
        ss_res = np.sum((truth_clean - estimate_clean) ** 2)
        ss_tot = np.sum((truth_clean - np.mean(truth_clean)) ** 2)

        if ss_tot == 0:
            value = np.nan
        else:
            r2 = 1 - (ss_res / ss_tot)
            value = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    return pd.DataFrame({"metric": ["adjusted_r_squared"], "value": [value]})


def rse(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Relative squared error.

    Ratio of squared error to the variance of truth values.
    Lower is better, with 0 being perfect.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1, 2, 3, 4, 5])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> rse(truth, estimate)
          metric     value
        0    rse  0.010204
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        ss_res = np.sum((truth_clean - estimate_clean) ** 2)
        ss_tot = np.sum((truth_clean - np.mean(truth_clean)) ** 2)

        if ss_tot == 0:
            value = np.nan
        else:
            value = ss_res / ss_tot

    return pd.DataFrame({"metric": ["rse"], "value": [value]})


# ============================================================================
# Additional Regression Metrics
# ============================================================================


def mda(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Mean directional accuracy.

    Proportion of times the predicted change direction matches actual change direction.
    Useful for time series forecasting.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1, 2, 3, 2, 3])
        >>> estimate = pd.Series([1.1, 2.1, 2.9, 2.2, 2.8])
        >>> mda(truth, estimate)
          metric  value
        0    mda    0.75
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) < 2:
        value = np.nan
    else:
        # Compute direction of change
        truth_direction = np.sign(np.diff(truth_clean))
        estimate_direction = np.sign(np.diff(estimate_clean))

        # Proportion of correct directions
        value = np.mean(truth_direction == estimate_direction)

    return pd.DataFrame({"metric": ["mda"], "value": [value]})


# ============================================================================
# Probabilistic Forecast Metrics
# ============================================================================


def crps(truth: pd.Series, mean=None, std=None, samples=None, **kwargs) -> pd.DataFrame:
    """
    Continuous Ranked Probability Score (CRPS).

    Measures the quality of probabilistic forecasts. Lower is better.
    Supports two forms:

    1. **Gaussian form**: Uses ``mean`` and ``std`` parameters.
       Formula: std * (z*(2*Phi(z)-1) + 2*phi(z) - 1/sqrt(pi))
       where z = (truth - mean) / std

    2. **Ensemble form**: Uses ``samples`` parameter (n_obs x n_samples array).
       Formula: E|X-y| - 0.5*E|X-X'|

    Args:
        truth: Actual observed values.
        mean: Predicted mean (for Gaussian form). Can also be passed as
              the second positional argument ``estimate``.
        std: Predicted standard deviation (for Gaussian form).
        samples: Ensemble samples array of shape (n_obs, n_samples).
        **kwargs: Additional arguments (for compatibility with metric_set).

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1.0, 2.0, 3.0])
        >>> crps(truth, mean=pd.Series([1.0, 2.0, 3.0]), std=pd.Series([0.1, 0.1, 0.1]))
          metric     value
        0   crps  0.056419
    """
    truth_arr = np.asarray(truth, dtype=float)

    # Handle metric_set compatibility: if mean is passed as positional 'estimate'
    # and std is not given, try to use kwargs
    if mean is not None and std is not None and samples is None:
        # Gaussian form
        mean_arr = np.asarray(mean, dtype=float)
        std_arr = np.asarray(std, dtype=float)

        # Remove NaN values
        mask = _valid_mask(truth_arr, mean_arr, std_arr)
        truth_clean = truth_arr[mask]
        mean_clean = mean_arr[mask]
        std_clean = std_arr[mask]

        if len(truth_clean) == 0:
            return pd.DataFrame({"metric": ["crps"], "value": [np.nan]})

        # Handle zero std (deterministic forecast)
        # For zero std, CRPS = |truth - mean|.
        # Y-2: divide only where std>0 so a std==0 element never raises an
        # "invalid value encountered in divide" RuntimeWarning (the eager
        # np.where computed the quotient for every element first).
        z = np.divide(
            truth_clean - mean_clean,
            std_clean,
            out=np.zeros_like(std_clean, dtype=np.float64),
            where=std_clean > 0,
        )

        # Standard normal PDF and CDF
        phi_z = stats.norm.pdf(z)
        Phi_z = stats.norm.cdf(z)

        # CRPS for Gaussian: std * (z*(2*Phi(z)-1) + 2*phi(z) - 1/sqrt(pi))
        crps_values = np.where(
            std_clean > 0,
            std_clean * (z * (2 * Phi_z - 1) + 2 * phi_z - 1 / np.sqrt(np.pi)),
            np.abs(truth_clean - mean_clean),
        )

        value = float(np.mean(crps_values))

    elif samples is not None:
        # Ensemble form
        samples_arr = np.asarray(samples, dtype=float)

        if samples_arr.ndim == 1:
            raise ValueError("samples must be 2D array of shape (n_obs, n_samples)")

        n_obs = len(truth_arr)
        if samples_arr.shape[0] != n_obs:
            raise ValueError(
                f"samples has {samples_arr.shape[0]} rows but truth has {n_obs} elements"
            )

        # CRPS = E|X-y| - 0.5*E|X-X'|
        n_samples = samples_arr.shape[1]
        crps_values = np.zeros(n_obs)

        for i in range(n_obs):
            if _safe_isnan(np.array([truth_arr[i]]))[0]:
                crps_values[i] = np.nan
                continue

            s = samples_arr[i, :]
            s = s[~np.isnan(s)]

            if len(s) == 0:
                crps_values[i] = np.nan
                continue

            # E|X - y|
            term1 = np.mean(np.abs(s - truth_arr[i]))

            # E|X - X'| via sorted samples (fair / unbiased estimator)
            s_sorted = np.sort(s)
            m = len(s_sorted)
            if m < 2:
                # Single sample: no pairwise spread term, CRPS reduces to |X - y|
                crps_values[i] = term1
                continue
            # Fair estimator uses 1/(m*(m-1)) normalization (not biased 1/m^2):
            # E|X - X'| = (2/(m*(m-1))) * sum_{i=1}^{m} s_i * (2*i - m - 1)
            indices = np.arange(1, m + 1)
            term2 = (2.0 / (m * (m - 1))) * np.sum(s_sorted * (2 * indices - m - 1))

            crps_values[i] = term1 - 0.5 * term2

        # Average over non-NaN observations
        valid = ~np.isnan(crps_values)
        value = float(np.mean(crps_values[valid])) if valid.any() else np.nan

    else:
        raise ValueError(
            "crps() requires either (mean, std) for Gaussian form " "or (samples) for ensemble form"
        )

    return pd.DataFrame({"metric": ["crps"], "value": [value]})


def pinball_loss(
    truth: pd.Series, estimate: pd.Series, quantile: float = 0.5, **kwargs
) -> pd.DataFrame:
    """
    Pinball (quantile) loss for evaluating quantile forecasts.

    Lower is better. At quantile=0.5, equals 0.5 * MAE.

    Args:
        truth: Actual observed values.
        estimate: Predicted quantile values.
        quantile: The quantile being evaluated (0 to 1). Default 0.5 (median).
        **kwargs: Additional arguments (for compatibility with metric_set).

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> pinball_loss(truth, estimate, quantile=0.5)
          metric     value
        0  pinball_loss  0.08
    """
    if not 0 <= quantile <= 1:
        raise ValueError(f"quantile must be between 0 and 1, got {quantile}")

    truth_arr = np.asarray(truth, dtype=float)
    estimate_arr = np.asarray(estimate, dtype=float)

    # Remove NaN values
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        return pd.DataFrame({"metric": ["pinball_loss"], "value": [np.nan]})

    diff = truth_clean - estimate_clean
    value = float(np.mean(np.where(diff >= 0, quantile * diff, (quantile - 1) * diff)))

    return pd.DataFrame({"metric": ["pinball_loss"], "value": [value]})


def quantile_score(
    truth: pd.Series,
    quantile_preds: pd.DataFrame,
    alphas: list = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Average pinball loss across multiple quantile predictions.

    Computes the pinball loss for each quantile and returns the mean
    across all quantiles, providing a single summary metric for the
    quality of a set of quantile forecasts.

    Args:
        truth: Actual observed values.
        quantile_preds: DataFrame with quantile prediction columns.
            Columns should be named '.pred_qXX' (e.g., '.pred_q10', '.pred_q50')
            or provided via the alphas parameter.
        alphas: List of quantile levels (floats in [0, 1]) corresponding to
            columns in quantile_preds. If None, inferred from column names
            matching the pattern '.pred_qXX'.
        **kwargs: Additional arguments (for compatibility with metric_set).

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> q_preds = pd.DataFrame({
        ...     '.pred_q10': [0.5, 1.5, 2.5, 3.5, 4.5],
        ...     '.pred_q50': [1.0, 2.0, 3.0, 4.0, 5.0],
        ...     '.pred_q90': [1.5, 2.5, 3.5, 4.5, 5.5],
        ... })
        >>> quantile_score(truth, q_preds, alphas=[0.1, 0.5, 0.9])
    """
    import re

    truth_arr = np.asarray(truth, dtype=float)

    if alphas is None:
        # Infer alphas from column names matching .pred_qXX pattern
        pattern = re.compile(r"^\.pred_q(\d+\.?\d*)$")
        alphas = []
        cols = []
        for col in quantile_preds.columns:
            m = pattern.match(col)
            if m:
                alphas.append(float(m.group(1)) / 100.0)
                cols.append(col)
        if not alphas:
            return pd.DataFrame({"metric": ["quantile_score"], "value": [np.nan]})
    else:
        # Build column names from alphas
        cols = []
        for a in alphas:
            pct = a * 100
            if pct == int(pct):
                col = f".pred_q{int(pct):02d}"
            else:
                col = f".pred_q{pct:g}"
            cols.append(col)

    losses = []
    for a, col in zip(alphas, cols):
        if col not in quantile_preds.columns:
            continue
        est = np.asarray(quantile_preds[col], dtype=float)
        mask = ~(_safe_isnan(truth_arr) | _safe_isnan(est))
        if mask.sum() == 0:
            continue
        diff = truth_arr[mask] - est[mask]
        loss = float(np.mean(np.where(diff >= 0, a * diff, (a - 1) * diff)))
        losses.append(loss)

    value = float(np.mean(losses)) if losses else np.nan

    return pd.DataFrame({"metric": ["quantile_score"], "value": [value]})


# ============================================================================
# Information Criteria Metrics
# ============================================================================


def aic(truth: pd.Series, estimate: pd.Series, n_params: int, **kwargs) -> pd.DataFrame:
    """
    Akaike Information Criterion (AIC).

    Estimates the relative quality of a statistical model for a given dataset.
    Lower values indicate a better model. Penalizes model complexity via n_params.

    The log-likelihood is computed under an OLS / Gaussian assumption:
        RSS = sum((truth - estimate)^2)
        log_likelihood = -(n/2) * ln(2*pi*RSS/n) - n/2
        AIC = 2*k - 2*log_likelihood

    Args:
        truth: Actual observed values
        estimate: Predicted values
        n_params: Number of model parameters (k), excluding the intercept
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> aic(truth, estimate, n_params=1)
          metric      value
        0    aic  -3.287...
    """
    import warnings as _warnings

    truth_arr = np.asarray(truth, dtype=float)
    estimate_arr = np.asarray(estimate, dtype=float)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    n = len(truth_clean)
    k = int(n_params)

    if n <= 0:
        _warnings.warn("aic(): no valid observations, returning NaN.", RuntimeWarning, stacklevel=2)
        return pd.DataFrame({"metric": ["aic"], "value": [np.nan]})

    rss = float(np.sum((truth_clean - estimate_clean) ** 2))

    if rss <= 0:
        # Perfect fit: log_likelihood → +inf, AIC → -inf; return NaN to signal degeneracy
        _warnings.warn(
            "aic(): RSS is zero (perfect fit), log-likelihood is undefined. Returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame({"metric": ["aic"], "value": [np.nan]})

    log_likelihood = -(n / 2.0) * np.log(2 * np.pi * rss / n) - n / 2.0
    value = 2.0 * k - 2.0 * log_likelihood

    if not np.isfinite(value):
        _warnings.warn(
            "aic(): computed value is not finite, returning NaN.", RuntimeWarning, stacklevel=2
        )
        value = np.nan

    return pd.DataFrame({"metric": ["aic"], "value": [value]})


def bic(truth: pd.Series, estimate: pd.Series, n_params: int, **kwargs) -> pd.DataFrame:
    """
    Bayesian Information Criterion (BIC).

    Similar to AIC but penalizes model complexity more strongly for large samples.
    Lower values indicate a better model.

    The log-likelihood is computed under an OLS / Gaussian assumption:
        RSS = sum((truth - estimate)^2)
        log_likelihood = -(n/2) * ln(2*pi*RSS/n) - n/2
        BIC = k*ln(n) - 2*log_likelihood

    Args:
        truth: Actual observed values
        estimate: Predicted values
        n_params: Number of model parameters (k), excluding the intercept
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> bic(truth, estimate, n_params=1)
          metric      value
        0    bic  -2.690...
    """
    import warnings as _warnings

    truth_arr = np.asarray(truth, dtype=float)
    estimate_arr = np.asarray(estimate, dtype=float)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    n = len(truth_clean)
    k = int(n_params)

    if n <= 0:
        _warnings.warn("bic(): no valid observations, returning NaN.", RuntimeWarning, stacklevel=2)
        return pd.DataFrame({"metric": ["bic"], "value": [np.nan]})

    rss = float(np.sum((truth_clean - estimate_clean) ** 2))

    if rss <= 0:
        _warnings.warn(
            "bic(): RSS is zero (perfect fit), log-likelihood is undefined. Returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame({"metric": ["bic"], "value": [np.nan]})

    log_likelihood = -(n / 2.0) * np.log(2 * np.pi * rss / n) - n / 2.0
    value = k * np.log(n) - 2.0 * log_likelihood

    if not np.isfinite(value):
        _warnings.warn(
            "bic(): computed value is not finite, returning NaN.", RuntimeWarning, stacklevel=2
        )
        value = np.nan

    return pd.DataFrame({"metric": ["bic"], "value": [value]})


def hqic(truth: pd.Series, estimate: pd.Series, n_params: int, **kwargs) -> pd.DataFrame:
    """
    Hannan-Quinn Information Criterion (HQIC).

    An information criterion that lies between AIC and BIC in terms of penalty
    strength. Lower values indicate a better model.

    The log-likelihood is computed under an OLS / Gaussian assumption:
        RSS = sum((truth - estimate)^2)
        log_likelihood = -(n/2) * ln(2*pi*RSS/n) - n/2
        HQIC = 2*k*ln(ln(n)) - 2*log_likelihood

    Args:
        truth: Actual observed values
        estimate: Predicted values
        n_params: Number of model parameters (k), excluding the intercept
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> hqic(truth, estimate, n_params=1)
          metric      value
        0   hqic  -2.936...
    """
    import warnings as _warnings

    truth_arr = np.asarray(truth, dtype=float)
    estimate_arr = np.asarray(estimate, dtype=float)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    n = len(truth_clean)
    k = int(n_params)

    if n <= 0:
        _warnings.warn(
            "hqic(): no valid observations, returning NaN.", RuntimeWarning, stacklevel=2
        )
        return pd.DataFrame({"metric": ["hqic"], "value": [np.nan]})

    if n < 3:
        # ln(ln(n)) is only defined for n > 1; ln(ln(2)) ≈ -0.37 is negative which
        # makes the HQIC penalty direction flip. Require n >= 3 for meaningful values.
        _warnings.warn(
            f"hqic(): n={n} is too small (need n >= 3 for meaningful HQIC). Returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame({"metric": ["hqic"], "value": [np.nan]})

    rss = float(np.sum((truth_clean - estimate_clean) ** 2))

    if rss <= 0:
        _warnings.warn(
            "hqic(): RSS is zero (perfect fit), log-likelihood is undefined. Returning NaN.",
            RuntimeWarning,
            stacklevel=2,
        )
        return pd.DataFrame({"metric": ["hqic"], "value": [np.nan]})

    log_likelihood = -(n / 2.0) * np.log(2 * np.pi * rss / n) - n / 2.0
    value = 2.0 * k * np.log(np.log(n)) - 2.0 * log_likelihood

    if not np.isfinite(value):
        _warnings.warn(
            "hqic(): computed value is not finite, returning NaN.", RuntimeWarning, stacklevel=2
        )
        value = np.nan

    return pd.DataFrame({"metric": ["hqic"], "value": [value]})


# ============================================================================
# Scaled Error Metrics
# ============================================================================


def rmsse(
    truth: pd.Series,
    estimate: pd.Series,
    training_data: Optional[pd.Series] = None,
    seasonal_period: int = 1,
    **kwargs,
) -> pd.DataFrame:
    """
    Root Mean Squared Scaled Error (M5 competition metric).

    RMSSE scales RMSE by the naive forecast RMSE on the training data.
    Requires training data to compute the scaling factor.

    Formula: sqrt(mean(e_t^2) / (1/(T-m) * sum((y_t - y_{t-m})^2)))

    Args:
        truth: Actual values (test data)
        estimate: Predicted values (test data)
        training_data: Training data for computing scaling factor (required)
        seasonal_period: Seasonal period for naive forecast (default: 1)
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> train = pd.Series([10, 12, 11, 13, 12, 14])
        >>> truth = pd.Series([15, 16, 17])
        >>> estimate = pd.Series([15.5, 15.8, 16.9])
        >>> rmsse(truth, estimate, training_data=train)
          metric     value
        0  rmsse  ...
    """
    if training_data is None:
        raise ValueError("RMSSE requires training data via 'training_data' parameter")

    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)
    train_arr = np.asarray(training_data)

    # Drop NaNs from the training series before computing the naive scaling
    # factor — fold training outcomes may carry NaN (e.g. lag/diff warm-up).
    train_arr = train_arr[~_safe_isnan(train_arr)]

    m = seasonal_period

    # Remove NaN values from test data
    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        mse_test = np.mean((truth_clean - estimate_clean) ** 2)

        if m <= 0 or len(train_arr) <= m:
            # Degenerate seasonal period (m<=0 would make train_arr[:-m] wrap
            # instead of shrinking, e.g. m=0 -> train_arr[:-0] == train_arr[:0])
            # or not enough training data for the naive difference.
            value = np.nan
        else:
            naive_errors_sq = (train_arr[m:] - train_arr[:-m]) ** 2
            naive_mse = np.mean(naive_errors_sq)

            if naive_mse == 0:
                value = np.nan
            else:
                value = np.sqrt(mse_test / naive_mse)

    return pd.DataFrame({"metric": ["rmsse"], "value": [value]})


# Tag RMSSE as requiring a training series. Note its parameter names differ
# from MASE (``training_data``/``seasonal_period``), so record them explicitly.
rmsse.requires_train = True
rmsse.train_param = "training_data"
rmsse.seasonal_param = "seasonal_period"


def wape(truth: pd.Series, estimate: pd.Series, **kwargs) -> pd.DataFrame:
    """
    Weighted Absolute Percentage Error.

    WAPE = sum(|y - yhat|) / sum(|y|)

    Unlike MAPE, WAPE is well-defined when individual truth values are zero,
    as long as the sum of absolute truth values is non-zero.

    Args:
        truth: Actual values
        estimate: Predicted values
        **kwargs: Additional arguments (for consistency with metric_set)

    Returns:
        DataFrame with columns: metric, value

    Examples:
        >>> truth = pd.Series([100, 200, 300])
        >>> estimate = pd.Series([110, 190, 310])
        >>> wape(truth, estimate)
          metric     value
        0   wape  0.0333...
    """
    truth_arr = np.asarray(truth)
    estimate_arr = np.asarray(estimate)

    mask = _valid_mask(truth_arr, estimate_arr)
    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]

    if len(truth_clean) == 0:
        value = np.nan
    else:
        sum_abs_truth = np.sum(np.abs(truth_clean))
        if sum_abs_truth == 0:
            value = np.nan
        else:
            value = np.sum(np.abs(truth_clean - estimate_clean)) / sum_abs_truth

    return pd.DataFrame({"metric": ["wape"], "value": [value]})


# ============================================================================
# Interval Calibration Metrics
# ============================================================================


def interval_coverage(
    truth: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    **kwargs,
) -> pd.DataFrame:
    """Empirical coverage: fraction of truth values inside [lower, upper].

    Precondition: ``lower <= upper`` for every row (a well-formed prediction
    interval). Inverted bounds (``lower > upper``) describe an empty set, so
    such rows correctly count as "not covered" without special-casing —
    unlike ``interval_width``/``winkler_score``, whose formulas produce a
    silently wrong (negative-width) result for inverted bounds instead.
    """
    truth = np.asarray(truth, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    valid = ~(np.isnan(truth) | np.isnan(lower) | np.isnan(upper))
    if valid.sum() == 0:
        return pd.DataFrame({"metric": ["interval_coverage"], "value": [np.nan]})
    covered = ((truth[valid] >= lower[valid]) & (truth[valid] <= upper[valid])).mean()
    return pd.DataFrame({"metric": ["interval_coverage"], "value": [float(covered)]})


# Tag interval metrics so ``metric_set`` routes the prediction-interval bounds
# (``lower``/``upper``) — and ``alpha`` for the Winkler score — to them, rather
# than naively calling ``fn(truth, estimate)`` and silently mislabelling the
# result. ``interval_takes_truth`` records whether the metric's signature begins
# with ``truth`` (coverage/winkler) or omits it entirely (width).
interval_coverage.requires_interval = True
interval_coverage.interval_takes_truth = True
interval_coverage.requires_alpha = False


def interval_width(
    lower: pd.Series,
    upper: pd.Series,
    **kwargs,
) -> pd.DataFrame:
    """Mean interval width: average of (upper - lower).

    Precondition: ``lower <= upper`` for every row (a well-formed prediction
    interval). "Width" is a magnitude and can never legitimately be negative,
    so rows with inverted bounds (``lower > upper`` — e.g. from an asymmetric
    conformal method with a small calibration set, or swapped lower/upper
    columns) are treated as invalid and excluded from the mean, the same way
    NaN bounds already are; a ``RuntimeWarning`` is raised when this happens.
    """
    import warnings as _warnings

    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    valid = ~(np.isnan(lower) | np.isnan(upper))
    inverted = valid & (lower > upper)
    if inverted.any():
        _warnings.warn(
            f"interval_width(): {int(inverted.sum())} row(s) have lower > upper "
            f"(inverted prediction-interval bounds); a 'width' can never be "
            f"negative, so these rows are excluded from the mean. Check the "
            f"conformal method / column order.",
            RuntimeWarning,
            stacklevel=2,
        )
        valid = valid & ~inverted
    if valid.sum() == 0:
        return pd.DataFrame({"metric": ["interval_width"], "value": [np.nan]})
    width = float(np.mean(upper[valid] - lower[valid]))
    return pd.DataFrame({"metric": ["interval_width"], "value": [width]})


# ``interval_width`` takes only ``(lower, upper)`` — no ``truth`` — so the router
# must NOT pass ``truth`` positionally. ``interval_takes_truth = False`` records
# this; the direct ``(lower, upper)`` signature is preserved for existing callers
# (the dashboard executor and several tests call it that way).
interval_width.requires_interval = True
interval_width.interval_takes_truth = False
interval_width.requires_alpha = False


def winkler_score(
    truth: pd.Series,
    lower: pd.Series,
    upper: pd.Series,
    alpha: float = 0.05,
    **kwargs,
) -> pd.DataFrame:
    """Winkler interval score: rewards narrow intervals, penalises misses.

    Score = width + (2/alpha) * undershoot + (2/alpha) * overshoot.
    Lower is better.

    Precondition: ``lower <= upper`` for every row (a well-formed prediction
    interval). With inverted bounds (``lower > upper``), the ``t < lo`` and
    ``t > hi`` branches can both fire for a truth value that falls inside the
    (nonsensical) inverted gap, double-penalizing while also folding in a
    negative width term — a number that looks like a valid score but isn't
    derived from a well-formed interval. Rows with inverted bounds are
    therefore treated as invalid and excluded, the same way NaN bounds
    already are; a ``RuntimeWarning`` is raised when this happens.
    """
    import warnings as _warnings

    truth = np.asarray(truth, dtype=float)
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    valid = ~(np.isnan(truth) | np.isnan(lower) | np.isnan(upper))
    inverted = valid & (lower > upper)
    if inverted.any():
        _warnings.warn(
            f"winkler_score(): {int(inverted.sum())} row(s) have lower > upper "
            f"(inverted prediction-interval bounds); these rows are excluded "
            f"since the score is not well-defined for an inverted interval. "
            f"Check the conformal method / column order.",
            RuntimeWarning,
            stacklevel=2,
        )
        valid = valid & ~inverted
    if valid.sum() == 0:
        return pd.DataFrame({"metric": ["winkler_score"], "value": [np.nan]})
    t, lo, hi = truth[valid], lower[valid], upper[valid]
    width = hi - lo
    penalty = np.where(t < lo, (2 / alpha) * (lo - t), 0.0) + np.where(
        t > hi, (2 / alpha) * (t - hi), 0.0
    )
    score = float(np.mean(width + penalty))
    return pd.DataFrame({"metric": ["winkler_score"], "value": [score]})


# ``winkler_score`` takes ``(truth, lower, upper, alpha)``. It needs the truth
# series AND the ``alpha`` significance level, so ``metric_set`` must route both.
winkler_score.requires_interval = True
winkler_score.interval_takes_truth = True
winkler_score.requires_alpha = True


# ============================================================================
# Weighted interval score
# ============================================================================

# Default central interval for a point forecast plus ``lower``/``upper``.
# 0.1 and 0.9 are an 80% interval (tail mass alpha = 0.2).
_DEFAULT_WIS_LEVELS = (0.1, 0.9)
_WIS_METRIC = "weighted_interval_score"


def _wis_frame(value: float) -> pd.DataFrame:
    return pd.DataFrame({"metric": [_WIS_METRIC], "value": [value]})


def _as_float_1d(values, name: str) -> np.ndarray:
    """Coerce one WIS input to a 1-d float array."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim == 2 and arr.shape[1] == 1:
        arr = arr.reshape(-1)
    if arr.ndim != 1:
        raise ValueError(
            f"{_WIS_METRIC}: '{name}' has shape {arr.shape}; pass a 1-d point "
            "forecast, or omit lower/upper and pass a quantile matrix"
        )
    return arr


def _check_length(truth: np.ndarray, **arrays: np.ndarray) -> None:
    n = len(truth)
    for name, arr in arrays.items():
        if len(arr) != n:
            raise ValueError(
                f"{_WIS_METRIC}: {name} has length {len(arr)} but truth has length {n}"
            )


def _validate_quantile_levels(levels: np.ndarray) -> None:
    if levels.size == 0:
        raise ValueError(f"{_WIS_METRIC}: quantile_levels is empty")
    for level in levels:
        if not np.isfinite(level) or not (0.0 < float(level) < 1.0):
            raise ValueError(f"{_WIS_METRIC}: quantile levels must lie in (0, 1), got {level}")
    if np.unique(np.round(levels.astype(float), decimals=10)).size != levels.size:
        raise ValueError(f"{_WIS_METRIC}: quantile_levels contains duplicates")


def _central_pair_levels(quantile_levels: Optional[Sequence[float]]) -> tuple:
    """Return ``(lower_level, upper_level, alpha)`` for one central interval.

    ``alpha`` is the tail mass outside the interval (0.2 for quantiles 0.1 and 0.9).
    """
    if quantile_levels is None:
        quantile_levels = _DEFAULT_WIS_LEVELS
    levels = [float(level) for level in quantile_levels]
    if len(levels) != 2:
        raise ValueError(
            f"{_WIS_METRIC}: with lower/upper, quantile_levels must be the two "
            f"probabilities of that central interval, got {levels}"
        )
    lower_level, upper_level = levels
    symmetric = np.isclose(lower_level + upper_level, 1.0)
    if not (0.0 < lower_level < upper_level < 1.0) or not symmetric:
        raise ValueError(
            f"{_WIS_METRIC}: quantile_levels must be a symmetric central interval "
            f"in (0, 1) (lower + upper == 1), got {(lower_level, upper_level)}"
        )
    alpha = float(lower_level + (1.0 - upper_level))
    return lower_level, upper_level, alpha


def _interval_score_parts(truth, lower, upper, alpha: float):
    """Unweighted Gneiting interval score parts (dispersion, under, over).

    ``under`` is the penalty when the observation is below ``lower``.
    ``over`` is the penalty when it is above ``upper``. ``alpha`` is the
    probability outside the central interval.
    """
    dispersion = upper - lower
    under = np.where(truth < lower, (2.0 / alpha) * (lower - truth), 0.0)
    over = np.where(truth > upper, (2.0 / alpha) * (truth - upper), 0.0)
    return dispersion, under, over


def _weighted_interval_rows(truth, point, intervals) -> np.ndarray:
    """Per-row WIS (scoringutils ``weigh=TRUE``, ``count_median_twice=FALSE``).

    The median/point absolute error has weight 1/2. Each central interval has
    weight 1, and its interval score is pre-multiplied by ``alpha / 2``. The
    denominator is ``K + 1/2``.
    """
    total = 0.5 * np.abs(truth - point)
    weight = 0.5
    for lower, upper, alpha in intervals:
        dispersion, under, over = _interval_score_parts(truth, lower, upper, alpha)
        total = total + (alpha / 2.0) * (dispersion + under + over)
        weight += 1.0
    return total / weight


def _pinball_wis_rows(truth, values, levels) -> np.ndarray:
    """Yardstick ``wis_one_quantile``: ``2 * mean(pinball)`` across levels."""
    diff = truth[:, None] - values
    alpha = np.asarray(levels, dtype=float)[None, :]
    pinball = np.where(diff >= 0.0, alpha * diff, (alpha - 1.0) * diff)
    return 2.0 * np.mean(pinball, axis=1)


def _central_pairs(levels: np.ndarray):
    """Pair symmetric central intervals.

    Returns ``(median_index or None, [(lo_idx, hi_idx, alpha), ...])``, or
    ``None`` when a non-median level has no complement. Yardstick still scores
    that grid with the pinball form.
    """
    used: set = set()
    median_index = None
    for index, level in enumerate(levels):
        if np.isclose(level, 0.5):
            if median_index is not None:
                return None
            median_index = index
            used.add(index)
    pairs = []
    for index, level in enumerate(levels):
        if index in used or float(level) > 0.5:
            continue
        partner = None
        for other_index, other in enumerate(levels):
            if other_index in used or other_index == index:
                continue
            complements = np.isclose(float(level) + float(other), 1.0)
            if complements and float(other) > float(level):
                partner = other_index
                break
        if partner is None:
            return None
        alpha = float(level + (1.0 - levels[partner]))
        pairs.append((index, partner, alpha))
        used.add(index)
        used.add(partner)
    if len(used) != len(levels):
        return None
    return median_index, pairs


def _pred_q_column(level: float) -> str:
    pct = float(level) * 100.0
    if pct == int(pct):
        return f".pred_q{int(pct):02d}"
    return f".pred_q{pct:g}"


def _matrix_from_frame(estimate: pd.DataFrame, quantile_levels: Optional[Sequence[float]]):
    """Quantile matrix ``(n, k)`` and levels from a prediction frame."""
    pattern = re.compile(r"^\.pred_q(\d+\.?\d*)$")
    inferred = []
    for col in estimate.columns:
        match = pattern.match(str(col))
        if match:
            inferred.append((float(match.group(1)) / 100.0, col))
    has_bounds = ".pred_lower" in estimate.columns and ".pred_upper" in estimate.columns
    has_point = ".pred" in estimate.columns

    if not inferred and has_bounds:
        if not has_point:
            raise ValueError(
                f"{_WIS_METRIC}: a lower/upper prediction frame also needs the "
                "point forecast in '.pred'"
            )
        lower_level, upper_level, _alpha = _central_pair_levels(quantile_levels)
        values = np.column_stack(
            [
                estimate[".pred_lower"].to_numpy(dtype=float),
                estimate[".pred"].to_numpy(dtype=float),
                estimate[".pred_upper"].to_numpy(dtype=float),
            ]
        )
        return values, np.array([lower_level, 0.5, upper_level], dtype=float)

    if not inferred:
        raise ValueError(
            f"{_WIS_METRIC}: pass lower= and upper= with a point forecast, or a "
            "frame with '.pred_qXX' columns (or '.pred_lower'/'.pred_upper')"
        )

    if quantile_levels is None:
        levels = [level for level, _col in inferred]
        columns = [col for _level, col in inferred]
    else:
        levels = [float(level) for level in quantile_levels]
        named = [_pred_q_column(level) for level in levels]
        if all(col in estimate.columns for col in named):
            columns = named
        elif len(levels) == len(inferred) and all(
            np.isclose(asked, found) for asked, (found, _col) in zip(levels, inferred)
        ):
            columns = [col for _level, col in inferred]
        else:
            raise ValueError(
                f"{_WIS_METRIC}: quantile_levels {levels} do not match columns "
                f"{list(estimate.columns)}"
            )
        # A requested central pair plus a separate point column is the
        # interval + median form. A full named grid is left as specified.
        if (
            has_point
            and len(levels) == 2
            and np.isclose(levels[0] + levels[1], 1.0)
            and not any(np.isclose(levels, 0.5))
        ):
            levels = list(levels) + [0.5]
            columns = list(columns) + [".pred"]

    if has_point and quantile_levels is None and not any(np.isclose(levels, 0.5)):
        # Interval columns without an explicit 0.5 still carry the point forecast.
        # Only do this when the inferred levels themselves form one central pair,
        # so a richer quantile grid is not silently mixed with '.pred'.
        if len(levels) == 2 and np.isclose(levels[0] + levels[1], 1.0):
            levels = list(levels) + [0.5]
            columns = list(columns) + [".pred"]

    return estimate[columns].to_numpy(dtype=float), np.asarray(levels, dtype=float)


def _matrix_from_estimate(estimate, quantile_levels: Optional[Sequence[float]], n_truth: int):
    if isinstance(estimate, pd.DataFrame):
        return _matrix_from_frame(estimate, quantile_levels)
    values = np.asarray(estimate, dtype=float)
    if values.ndim != 2:
        raise ValueError(
            f"{_WIS_METRIC}: pass lower= and upper= around the point forecast, "
            "or a 2-d quantile matrix with quantile_levels="
        )
    if quantile_levels is None or values.shape[1] != len(list(quantile_levels)):
        raise ValueError(
            f"{_WIS_METRIC}: a quantile matrix needs quantile_levels of length "
            f"{values.shape[1]}"
        )
    if values.shape[0] != n_truth:
        raise ValueError(
            f"{_WIS_METRIC}: estimate has {values.shape[0]} rows but truth has length {n_truth}"
        )
    return values, np.asarray([float(level) for level in quantile_levels], dtype=float)


def _drop_inverted_interval_rows(truth, values, pairs):
    """Drop rows whose central interval is upside down. Returns kept slices."""
    keep = np.ones(len(truth), dtype=bool)
    inverted = 0
    for lo_idx, hi_idx, _alpha in pairs:
        bad = values[:, lo_idx] > values[:, hi_idx]
        inverted += int(np.sum(bad & keep))
        keep &= ~bad
    if inverted:
        warnings.warn(
            f"{_WIS_METRIC}: {inverted} row(s) have a lower quantile above its "
            "upper quantile; those rows are excluded.",
            RuntimeWarning,
            stacklevel=3,
        )
    return truth[keep], values[keep]


def _score_quantile_matrix(truth: np.ndarray, values: np.ndarray, levels: np.ndarray) -> float:
    _validate_quantile_levels(levels)
    row_bad = _safe_isnan(truth) | np.isnan(values).any(axis=1)
    _warn_dropped(int(np.sum(row_bad)), len(truth), depth=2)
    truth = truth[~row_bad]
    values = values[~row_bad]
    if len(truth) == 0:
        return float("nan")
    paired = _central_pairs(levels)
    if paired is None:
        return float(np.mean(_pinball_wis_rows(truth, values, levels)))
    median_index, pairs = paired
    truth, values = _drop_inverted_interval_rows(truth, values, pairs)
    if len(truth) == 0:
        return float("nan")
    if median_index is None:
        total = np.zeros(len(truth), dtype=float)
        for lo_idx, hi_idx, alpha in pairs:
            dispersion, under, over = _interval_score_parts(
                truth, values[:, lo_idx], values[:, hi_idx], alpha
            )
            total = total + (alpha / 2.0) * (dispersion + under + over)
        return float(np.mean(total / float(len(pairs))))
    point = values[:, median_index]
    intervals = [(values[:, lo_idx], values[:, hi_idx], alpha) for lo_idx, hi_idx, alpha in pairs]
    return float(np.mean(_weighted_interval_rows(truth, point, intervals)))


def weighted_interval_score(
    truth: pd.Series,
    estimate,
    lower: Optional[pd.Series] = None,
    upper: Optional[pd.Series] = None,
    quantile_levels: Optional[Sequence[float]] = None,
    **kwargs,
) -> pd.DataFrame:
    """Weighted interval score (WIS) for a point forecast plus central intervals.

    Lower is better. The metric column is ``weighted_interval_score``.

    This is the scoringutils / Bracher decomposition with interval scores
    weighted by ``alpha / 2`` and the median (point) absolute error weighted
    by ``1/2`` (``count_median_twice=False``):

        WIS = (1/2 * |y - m| + sum_k (alpha_k / 2) * IS_k) / (K + 1/2)

    ``IS`` is the interval score, ``(upper - lower) + (2/alpha)`` times the
    distance outside the interval. ``alpha`` is the probability outside a
    central interval (0.2 when the bounds are the 0.1 and 0.9 quantiles).
    On the same quantile levels this equals yardstick's
    ``weighted_interval_score`` (``2 * mean(pinball)``, yardstick v1.4.0).

    Pass the point forecast as ``estimate`` and one central interval as
    ``lower`` / ``upper``. ``quantile_levels`` defaults to ``(0.1, 0.9)``.
    ``metric_set`` and ``fit_resamples`` use that shape when the prediction
    frame has ``.pred_lower`` and ``.pred_upper``. Those columns are read as
    the 0.1 and 0.9 quantiles unless ``quantile_levels`` says otherwise.

    Alternatively pass a quantile matrix or a frame with ``.pred_qXX``
    columns (and ``quantile_levels``). A frame that only has ``.pred``,
    ``.pred_lower`` and ``.pred_upper`` is the interval-plus-point form.
    Levels that are not symmetric central intervals fall back to yardstick's
    pinball average. Rows with missing values, and rows with an inverted
    interval, are dropped with a warning.

    Examples:
        >>> truth = pd.Series([5.0, 0.0, 6.0])
        >>> point = pd.Series([4.0, 4.0, 4.0])
        >>> lower = pd.Series([2.0, 2.0, 2.0])
        >>> upper = pd.Series([8.0, 8.0, 8.0])
        >>> weighted_interval_score(truth, point, lower=lower, upper=upper)
           metric     value
        0  weighted_interval_score  1.622222
    """
    truth_arr = _as_float_1d(truth, "truth")
    if (lower is None) ^ (upper is None):
        raise ValueError(f"{_WIS_METRIC}: pass both lower and upper, or neither")

    if lower is not None and upper is not None:
        point = _as_float_1d(estimate, "estimate")
        lower_arr = _as_float_1d(lower, "lower")
        upper_arr = _as_float_1d(upper, "upper")
        _check_length(truth_arr, estimate=point, lower=lower_arr, upper=upper_arr)
        lower_level, upper_level, _alpha = _central_pair_levels(quantile_levels)
        values = np.column_stack([lower_arr, point, upper_arr])
        levels = np.array([lower_level, 0.5, upper_level], dtype=float)
        return _wis_frame(_score_quantile_matrix(truth_arr, values, levels))

    values, levels = _matrix_from_estimate(estimate, quantile_levels, len(truth_arr))
    if values.shape[0] != len(truth_arr):
        raise ValueError(
            f"{_WIS_METRIC}: estimate has {values.shape[0]} rows but truth has length "
            f"{len(truth_arr)}"
        )
    return _wis_frame(_score_quantile_matrix(truth_arr, values, levels))


weighted_interval_score.requires_interval = True
weighted_interval_score.interval_takes_truth = True
weighted_interval_score.interval_takes_estimate = True
weighted_interval_score.requires_alpha = False
weighted_interval_score.direction = "minimize"
register_metric_direction(_WIS_METRIC, "minimize")


# ============================================================================
# Rank information coefficient
# ============================================================================


def _spearman_corr(left: np.ndarray, right: np.ndarray) -> float:
    """Spearman correlation, or NaN when it is undefined.

    A constant side has no rank variation. Returning NaN here matches
    ``scipy.stats.spearmanr`` and avoids its ``ConstantInputWarning``.
    """
    if left.size < 2 or right.size < 2:
        return float("nan")
    if np.unique(left).size < 2 or np.unique(right).size < 2:
        return float("nan")
    corr = stats.spearmanr(left, right)[0]
    if corr is None or not np.isfinite(corr):
        return float("nan")
    return float(corr)


def rank_ic(
    truth: pd.Series,
    estimate: pd.Series,
    group=None,
    min_obs: int = 2,
    **kwargs,
) -> pd.DataFrame:
    """Spearman rank information coefficient between outcomes and predictions.

    This is the rank-IC objective Strategy Lab maximises inside Optuna
    (``_tune_xgb`` calls ``scipy.stats.spearmanr(pred, target)`` on the pooled
    validation window). With ``group=None`` the correlation is that pooled
    Spearman, so ``metric_set(rank_ic)`` and ``tune_*`` can use it directly.

    Pass ``group`` (aligned by position with ``truth``, typically the date) to
    average the within-group Spearman correlations. Strategy Lab's realised-IC
    diagnostic skips a cross-section unless more than five names overlap;
    ``min_obs=6`` applies that filter. Groups smaller than ``min_obs``, and
    groups whose correlation is undefined, are left out of the mean.

    Ties use average ranks, the same convention as ``scipy.stats.spearmanr``
    and ``Series.corr(method="spearman")``. Rows with a missing outcome,
    prediction, or group are dropped.

    Higher is better. The metric column is ``rank_ic``.
    """
    if min_obs < 2:
        raise ValueError(f"rank_ic: min_obs must be >= 2, got {min_obs}")

    truth_arr = np.asarray(truth, dtype=float)
    estimate_arr = np.asarray(estimate, dtype=float)
    if truth_arr.ndim != 1 or estimate_arr.ndim != 1:
        raise ValueError("rank_ic: truth and estimate must be 1-dimensional")
    if truth_arr.shape[0] != estimate_arr.shape[0]:
        raise ValueError(
            "rank_ic: truth and estimate must have the same length "
            f"({truth_arr.shape[0]} vs {estimate_arr.shape[0]})"
        )

    if group is None:
        mask = _valid_mask(truth_arr, estimate_arr)
        group_arr = None
    else:
        group_arr = np.asarray(group)
        if group_arr.ndim != 1 or group_arr.shape[0] != truth_arr.shape[0]:
            raise ValueError(
                "rank_ic: group must be 1-dimensional and the same length as truth "
                f"({getattr(group_arr, 'shape', None)} vs {truth_arr.shape[0]})"
            )
        mask = _valid_mask(truth_arr, estimate_arr, group_arr)

    truth_clean = truth_arr[mask]
    estimate_clean = estimate_arr[mask]
    if group_arr is None:
        if truth_clean.size < min_obs:
            value = float("nan")
        else:
            value = _spearman_corr(truth_clean, estimate_clean)
    else:
        grouped = pd.DataFrame(
            {
                "truth": truth_clean,
                "estimate": estimate_clean,
                "group": group_arr[mask],
            }
        )
        values = []
        for _, part in grouped.groupby("group", sort=False):
            if len(part) < min_obs:
                continue
            part_ic = _spearman_corr(part["truth"].to_numpy(), part["estimate"].to_numpy())
            if np.isfinite(part_ic):
                values.append(part_ic)
        value = float(np.mean(values)) if values else float("nan")

    return pd.DataFrame({"metric": ["rank_ic"], "value": [value]})


rank_ic.direction = "maximize"
register_metric_direction("rank_ic", "maximize")


# ============================================================================
# Metric Set Composer
# ============================================================================


def metric_set(*metrics: Callable) -> Callable:
    """
    Create a metric set that computes multiple metrics at once.

    ``TypeError`` and ``ValueError`` (programming or shape errors) are re-raised
    immediately so callers notice mismatched arrays or wrong argument types.
    Genuine numeric computation errors emit a ``RuntimeWarning`` and return NaN.

    Scale-free time-series metrics (``mase``, ``rmsse``) require the fold's
    training-outcome series. The evaluate pipelines (tune, workflowsets,
    backtests) thread it via the ``train`` keyword and an optional seasonal
    period ``m``::

        my_metrics(truth, estimate, train=train_outcome, m=12)

    Each train-requiring metric is dispatched its training series under its own
    parameter name (``mase`` uses ``train``/``m``; ``rmsse`` uses
    ``training_data``/``seasonal_period``). When a train-requiring metric is in
    the set but no ``train`` series is supplied, that metric is **skipped with a
    RuntimeWarning** rather than crashing the whole set (which would otherwise
    silently return an empty metrics frame to the caller).

    Interval-calibration metrics (``interval_coverage``, ``interval_width``,
    ``winkler_score``, ``weighted_interval_score``) have divergent signatures
    that take prediction-interval bounds rather than only a point ``estimate``.
    They are routed via the ``lower``/``upper`` (and ``alpha`` for
    ``winkler_score``) keywords. ``weighted_interval_score`` also receives the
    point forecast as the median component::

        my_metrics(truth, estimate, lower=lower, upper=upper, alpha=0.05)

    Without this routing the dispatcher would naively call
    ``interval_width(truth, estimate)``, binding ``lower=truth, upper=estimate``,
    and silently return ``mean(estimate - truth)`` mislabelled as the interval
    width. When an interval metric is in the set but no ``lower``/``upper`` bounds
    are supplied, that metric is **skipped with a RuntimeWarning** rather than
    producing a bogus value.

    Args:
        *metrics: Metric functions to include

    Returns:
        Function that computes all metrics and returns combined DataFrame

    Examples:
        >>> truth = pd.Series([1, 2, 3, 4, 5])
        >>> estimate = pd.Series([1.1, 2.2, 2.9, 4.1, 4.8])
        >>> my_metrics = metric_set(rmse, mae, r_squared)
        >>> my_metrics(truth, estimate)
              metric     value
        0       rmse  0.141421
        1        mae  0.160000
        2  r_squared  0.989796
    """
    import warnings

    def compute(truth, estimate, train=None, m=None, lower=None, upper=None, alpha=None, **kwargs):
        """Compute all metrics in the set.

        ``train`` (and optional seasonal period ``m``) are consumed here and
        routed only to metrics that require a training series, so that passing a
        training outcome to a mixed metric set never raises ``TypeError`` on the
        scale-free-agnostic metrics (e.g. ``rmse``).

        ``lower``/``upper`` (and ``alpha``) are consumed here and routed only to
        interval-calibration metrics, so the dispatcher never naively calls them
        as ``fn(truth, estimate)`` — which would silently mislabel the result.
        """
        results = []
        for metric_fn in metrics:
            metric_name = getattr(metric_fn, "__name__", str(metric_fn))
            call_kwargs = dict(kwargs)

            # Route prediction-interval bounds (and alpha) only to interval
            # metrics, calling each with its own signature: coverage/winkler take
            # (truth, lower, upper[, alpha]); width takes (lower, upper);
            # weighted_interval_score also takes the point estimate as the median.
            if getattr(metric_fn, "requires_interval", False):
                if lower is None or upper is None:
                    warnings.warn(
                        f"Metric '{metric_name}' requires prediction-interval "
                        f"bounds via 'lower'/'upper' but none were provided; "
                        f"skipping this metric. Thread the interval bounds "
                        f"through as metric_set(...)(truth, estimate, "
                        f"lower=lower, upper=upper).",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                if getattr(metric_fn, "requires_alpha", False) and alpha is not None:
                    call_kwargs["alpha"] = alpha
                try:
                    if getattr(metric_fn, "interval_takes_estimate", False):
                        result = metric_fn(truth, estimate, lower=lower, upper=upper, **call_kwargs)
                    elif getattr(metric_fn, "interval_takes_truth", True):
                        result = metric_fn(truth, lower, upper, **call_kwargs)
                    else:
                        result = metric_fn(lower, upper, **call_kwargs)
                    results.append(result)
                except (TypeError, ValueError):
                    raise
                except Exception as e:
                    warnings.warn(
                        f"Metric '{metric_name}' failed with error: {e}. " f"Returning NaN.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    results.append(pd.DataFrame({"metric": [metric_name], "value": [np.nan]}))
                continue

            # Route the training series + seasonal period only to metrics that
            # declare they need them, using each metric's own parameter names.
            if getattr(metric_fn, "requires_train", False):
                if train is None:
                    # No train series available for this evaluate path — skip
                    # this metric (warn) rather than crash the whole set.
                    #
                    # Warn on EVERY call: callers (and tests) rely on the skip
                    # being observable per-invocation. A module-level "warn once"
                    # dedup was tried and removed — it silently muffled the
                    # warning for every later caller in the same process, which
                    # hid genuine train-less misuse and broke per-call
                    # pytest.warns assertions across the suite.
                    _TRAINLESS_METRIC_WARNED.add(metric_name)
                    warnings.warn(
                        f"Metric '{metric_name}' requires a training series via "
                        f"'train' but none was provided; skipping this metric. "
                        f"Thread the fold's training outcomes through as "
                        f"metric_set(...)(truth, estimate, train=train) to "
                        f"compute it.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue
                train_param = getattr(metric_fn, "train_param", "train")
                call_kwargs[train_param] = train
                if m is not None:
                    seasonal_param = getattr(metric_fn, "seasonal_param", "m")
                    call_kwargs[seasonal_param] = m

            try:
                result = metric_fn(truth, estimate, **call_kwargs)
                results.append(result)
            except (TypeError, ValueError):
                # Programming/shape errors — re-raise so callers (tune, workflowsets)
                # see them immediately rather than silently receiving NaN metrics.
                raise
            except Exception as e:
                # Genuine numeric computation failure (e.g. division by zero during
                # a scipy optimisation step) — emit a RuntimeWarning and return NaN.
                warnings.warn(
                    f"Metric '{metric_name}' failed with error: {e}. Returning NaN.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                results.append(pd.DataFrame({"metric": [metric_name], "value": [np.nan]}))

        if len(results) == 0:
            return pd.DataFrame(columns=["metric", "value"])

        return pd.concat(results, ignore_index=True)

    # Preserve metric names for introspection
    compute.metrics = [m.__name__ for m in metrics]
    # Expose whether any member metric needs a training series so callers can
    # decide to thread one (or filter it out).
    compute.requires_train = any(getattr(m, "requires_train", False) for m in metrics)
    # Expose whether any member metric needs prediction-interval bounds so callers
    # can decide to thread ``lower``/``upper`` (and ``alpha``) through.
    compute.requires_interval = any(getattr(m, "requires_interval", False) for m in metrics)

    return compute
