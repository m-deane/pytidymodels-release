"""
Abstract base class for time series engines.

Provides shared functionality for date handling, residual computation,
and standardized output building that was previously duplicated across
individual time series engine implementations.

Engines can optionally inherit from TimeSeriesEngine instead of Engine
to get these shared utilities. This is not required -- engines that inherit
from Engine directly continue to work.
"""

from abc import abstractmethod
from typing import Dict, Any, List, Literal, Optional, Union
import pandas as pd
import numpy as np

from py_parsnip.engine_registry import Engine
from py_parsnip.model_spec import ModelSpec, ModelFit


def _normalize_alpha(alpha):
    """Normalize alpha parameter to a sorted list of floats.

    Args:
        alpha: Single float or list of floats (quantile levels between 0 and 1).

    Returns:
        Sorted list of floats.

    Raises:
        ValueError: If any alpha value is outside [0, 1].
    """
    if alpha is None:
        return None
    if isinstance(alpha, (int, float)):
        alpha = [float(alpha)]
    else:
        alpha = [float(a) for a in alpha]
    for a in alpha:
        if not 0 <= a <= 1:
            raise ValueError(f"alpha values must be between 0 and 1, got {a}")
    return sorted(alpha)


def _alpha_to_col_name(alpha_val: float) -> str:
    """Convert an alpha value to a standardized quantile column name.

    Examples:
        0.1  -> '.pred_q10'
        0.05 -> '.pred_q05'
        0.5  -> '.pred_q50'
        0.975 -> '.pred_q97.5'
    """
    pct = alpha_val * 100
    if pct == int(pct):
        return f".pred_q{int(pct):02d}"
    else:
        return f".pred_q{pct:g}"


def _alpha_to_level(alpha_val: float) -> float:
    """Convert alpha (tail probability) to statsforecast level (coverage %).

    alpha=0.1 means 10th percentile, so symmetric interval needs level=80
    (from 10th to 90th). For a single quantile, we compute the level
    that places that quantile at one of the interval bounds.

    For alpha < 0.5: level = 100 - 2*alpha*100  (alpha is the lower tail)
    For alpha > 0.5: level = 100 - 2*(1-alpha)*100  (alpha is the upper tail)
    For alpha = 0.5: level = 0 (just the median/mean)
    """
    if alpha_val == 0.5:
        return 0
    if alpha_val < 0.5:
        return 100 - 2 * alpha_val * 100
    else:
        return 100 - 2 * (1 - alpha_val) * 100


class TimeSeriesEngine(Engine):
    """Abstract base class for time series engines.

    Extends Engine with shared utilities for time series models:
    - Date column inference
    - Frequency detection
    - Residual diagnostics (delegates to centralized metrics_utils)
    - Standardized outputs/stats DataFrame builders
    - Quantile prediction support (type="quantile" with alpha parameter)

    Subclasses must implement fit_raw() and predict_raw() (raw path)
    and may raise NotImplementedError for fit()/predict() (standard path).
    """

    @abstractmethod
    def fit_raw(
        self,
        spec: ModelSpec,
        data: pd.DataFrame,
        formula: str,
        date_col: Optional[str] = None,
        **kwargs,
    ) -> tuple[Dict[str, Any], Any]:
        """Fit model on raw data (bypasses hardhat molding).

        Args:
            spec: ModelSpec with model configuration
            data: Training data DataFrame
            formula: Formula string (e.g., "y ~ x1 + x2")
            date_col: Name of date column or '__index__' for DatetimeIndex

        Returns:
            Tuple of (fit_data dict, blueprint)

        Note:
            Exogenous variables are inferred from formula via _parse_ts_formula().
            Store exog_vars in fit_data for use at prediction time.
        """
        ...

    @abstractmethod
    def predict_raw(
        self,
        fit: ModelFit,
        new_data: pd.DataFrame,
        type: Literal["numeric", "class", "prob", "conf_int", "quantile"] = "numeric",
        alpha: Optional[Union[float, List[float]]] = None,
    ) -> pd.DataFrame:
        """Generate predictions from fitted model.

        Args:
            fit: ModelFit with fitted model
            new_data: DataFrame for prediction
            type: Prediction type. Use "quantile" with alpha for quantile forecasts.
            alpha: Quantile level(s) for type="quantile". Float or list of floats
                in [0, 1]. E.g., alpha=0.1 returns 10th percentile forecast.
                alpha=[0.1, 0.5, 0.9] returns 10th, 50th, and 90th percentile.

        Returns:
            DataFrame with predictions. For type="quantile":
            - Always includes .pred (point forecast / median)
            - Columns .pred_qXX for each requested quantile
            - If alpha is a single float, also includes .pred_lower/.pred_upper

        Note:
            If fitted with exogenous variables, new_data must contain those columns.
            Raise ValueError with a clear message listing missing columns.
        """
        ...

    def _infer_date_column(self, data: pd.DataFrame) -> Optional[str]:
        """Find datetime column in DataFrame.

        Returns the name of the first datetime column found,
        '__index__' if the index is a DatetimeIndex,
        or None if no datetime column exists.
        """
        if isinstance(data.index, pd.DatetimeIndex):
            return "__index__"
        for col in data.columns:
            if pd.api.types.is_datetime64_any_dtype(data[col]):
                return col  # type: ignore[no-any-return]
        return None

    def _infer_frequency(self, dates: pd.Series) -> Optional[str]:
        """Infer time series frequency from a date series.

        Args:
            dates: Series or array of datetime values

        Returns:
            Pandas frequency string (e.g., 'D', 'MS', 'W') or None
        """
        try:
            return pd.infer_freq(dates)  # type: ignore[no-any-return]
        except (ValueError, TypeError):
            return None

    def _calculate_residual_diagnostics(self, residuals: np.ndarray) -> Dict[str, float]:
        """Calculate residual diagnostic statistics using shared utility."""
        from py_parsnip.utils.metrics_utils import calculate_residual_diagnostics

        return calculate_residual_diagnostics(residuals)

    def _split_in_out(self, requested_dates, train_dates, fitted_array):
        """Map requested dates to in-sample fitted values vs out-of-sample positions.

        Returns (in_sample_values, out_of_sample_mask) where:
          - in_sample_values: np.ndarray aligned to requested_dates; entries that fall
            within train_dates carry the DATE-MATCHED fitted value, NaN elsewhere.
          - out_of_sample_mask: boolean np.ndarray, True where the requested date is
            after the last train date (needs forecasting).

        Uses exact date matching (pd.Index.get_indexer) so interior in-sample windows
        return the correct rows, not a leading prefix.

        Args:
            requested_dates: array-like of dates being predicted (length = n requested).
            train_dates: array-like of training dates (aligned to fitted_array).
            fitted_array: array-like of fitted values, one per training date.

        Returns:
            Tuple of (in_sample_values, out_of_sample_mask), both length n requested.
            If requested_dates is empty, returns two empty arrays.
            If train_dates is empty/None, all entries are out-of-sample (NaN in_sample,
            all-True mask).
        """
        # Coerce requested_dates to a pandas DatetimeIndex (handles scalar, Series,
        # ndarray, list, or a pandas Index).
        req_index = pd.Index(np.atleast_1d(np.asarray(requested_dates, dtype="object")))
        try:
            req_index = pd.DatetimeIndex(pd.to_datetime(req_index))
        except (ValueError, TypeError):
            # Non-datetime requested dates: cannot date-match, treat all as
            # out-of-sample so the caller falls back to forecasting.
            n_req = len(req_index)
            return np.full(n_req, np.nan), np.ones(n_req, dtype=bool)

        n_req = len(req_index)
        if n_req == 0:
            return np.array([], dtype=float), np.array([], dtype=bool)

        # Handle empty / missing training dates: everything is out-of-sample.
        if train_dates is None or len(np.atleast_1d(np.asarray(train_dates))) == 0:
            return np.full(n_req, np.nan), np.ones(n_req, dtype=bool)

        train_index = pd.Index(np.atleast_1d(np.asarray(train_dates, dtype="object")))
        try:
            train_index = pd.DatetimeIndex(pd.to_datetime(train_index))
        except (ValueError, TypeError):
            return np.full(n_req, np.nan), np.ones(n_req, dtype=bool)

        fitted_values = np.asarray(fitted_array, dtype=float).ravel()

        # BUG-003: pandas Index.get_indexer raises InvalidIndexError when the
        # training index contains duplicate dates (e.g. panel/global data folded
        # to a single series, or repeated timestamps). Deduplicate by keeping the
        # first occurrence of each date so in-sample matching stays well-defined
        # instead of crashing the predict path.
        if train_index.has_duplicates:
            first_pos = ~train_index.duplicated(keep="first")
            train_index = train_index[first_pos]
            # Realign fitted values to the de-duplicated training index.
            keep_positions = np.flatnonzero(first_pos)
            keep_positions = keep_positions[keep_positions < len(fitted_values)]
            fitted_values = np.asarray(fitted_values[keep_positions], dtype=float).ravel()

        # In-sample: exact date match into the training index.
        positions = train_index.get_indexer(req_index)
        in_sample_values = np.full(n_req, np.nan, dtype=float)
        matched = positions != -1
        # Guard against positions that exceed the fitted array length.
        valid = matched & (positions < len(fitted_values))
        if valid.any():
            in_sample_values[valid] = fitted_values[positions[valid]]

        # Out-of-sample: strictly after the last training date.
        train_max = train_index.max()
        out_of_sample_mask = req_index > train_max

        return in_sample_values, np.asarray(out_of_sample_mask, dtype=bool)

    def _maybe_in_sample(self, fit, new_data, date_index, type, alpha=None):
        """Return a DATE-MATCHED in-sample prediction frame, or None to forecast.

        For forward-only engines (e.g. statsforecast), this short-circuits the
        predict path when ALL requested dates fall within the training window —
        returning the model's fitted values at the matching dates. Returns None
        when any requested date is out-of-sample, so the caller proceeds with its
        normal forward forecast (the dominant case, left untouched).

        Builds in-sample intervals/quantiles from the in-sample residual std
        (no horizon growth, since these are fitted values, not multi-step forecasts).

        Args:
            fit: ModelFit; fit.fit_data must carry "dates", "fitted", and may carry
                "residuals".
            new_data: prediction DataFrame (used to recover dates if date_index is None).
            date_index: the date index to stamp on the returned frame, or None.
            type: "numeric", "conf_int", or "quantile".
            alpha: quantile level(s) for type="quantile".

        Returns:
            pd.DataFrame with .pred (+ intervals/quantiles), or None.
        """
        train_dates = fit.fit_data.get("dates")
        fitted = fit.fit_data.get("fitted")
        if train_dates is None or fitted is None or len(new_data) == 0:
            return None

        requested_dates = date_index
        if requested_dates is None:
            inferred = self._infer_date_column(new_data)
            if inferred == "__index__":
                requested_dates = new_data.index
            elif inferred is not None:
                requested_dates = new_data[inferred]
        if requested_dates is None:
            return None

        try:
            in_sample_vals, oos_mask = self._split_in_out(requested_dates, train_dates, fitted)
        except (TypeError, ValueError, pd.errors.InvalidIndexError):
            # BUG-003: InvalidIndexError can surface from duplicate-date matching
            # even after deduplication (e.g. duplicate REQUESTED dates). Defer to
            # the engine's forward forecast rather than crash.
            return None

        # Any out-of-sample date -> defer to the engine's forward forecast.
        if bool(np.any(oos_mask)):
            return None

        if type == "numeric":
            result = pd.DataFrame({".pred": in_sample_vals})
        else:
            # BUG-005 / F1-interval: derive the interval width from a real
            # residual standard deviation. When residuals are unavailable (or too
            # few to estimate a std), DO NOT fabricate a flat 0.1*std band — emit
            # NaN bounds and warn so downstream code surfaces the missing
            # uncertainty rather than reporting a fictitious interval.
            residuals = fit.fit_data.get("residuals")
            resid_arr = None
            if residuals is not None:
                resid_arr = np.asarray(residuals, dtype=float).ravel()
                resid_arr = resid_arr[np.isfinite(resid_arr)]
            if resid_arr is not None and len(resid_arr) > 1:
                resid_std = float(np.std(resid_arr, ddof=1))
            else:
                resid_std = np.nan
                import warnings

                warnings.warn(
                    "In-sample prediction intervals are unavailable because the "
                    "fitted model did not retain residuals; returning NaN interval "
                    "bounds instead of fabricating a band. Point predictions (.pred) "
                    "are still returned.",
                    stacklevel=2,
                )
            if type == "conf_int":
                result = pd.DataFrame(
                    {
                        ".pred": in_sample_vals,
                        ".pred_lower": in_sample_vals - 1.96 * resid_std,
                        ".pred_upper": in_sample_vals + 1.96 * resid_std,
                    }
                )
            else:  # quantile
                from scipy.stats import norm

                alphas = _normalize_alpha(alpha)
                if alphas is None:
                    raise ValueError("alpha parameter is required for type='quantile'")
                result = pd.DataFrame({".pred": in_sample_vals})
                for a in alphas:
                    result[_alpha_to_col_name(a)] = in_sample_vals + norm.ppf(a) * resid_std
                if len(alphas) == 1:
                    a = alphas[0]
                    if a < 0.5:
                        result[".pred_lower"] = in_sample_vals + norm.ppf(a) * resid_std
                        result[".pred_upper"] = in_sample_vals + norm.ppf(1 - a) * resid_std
                    elif a > 0.5:
                        result[".pred_lower"] = in_sample_vals + norm.ppf(1 - a) * resid_std
                        result[".pred_upper"] = in_sample_vals + norm.ppf(a) * resid_std

        if date_index is not None:
            result.index = date_index
        return result

    def _build_outputs_df(
        self,
        dates,
        actuals: np.ndarray,
        fitted: np.ndarray,
        residuals: np.ndarray,
        split: str = "train",
        model_name: str = "",
        model_group_name: str = "",
        group: str = "global",
    ) -> pd.DataFrame:
        """Build standardized outputs DataFrame.

        Args:
            dates: Date values (array-like)
            actuals: Actual observed values
            fitted: Model fitted/predicted values
            residuals: Residuals (actuals - fitted)
            split: Data split identifier ('train' or 'test')
            model_name: Model name for metadata column
            model_group_name: Model group name for metadata column
            group: Group identifier for nested models

        Returns:
            DataFrame with columns: date, actuals, fitted, forecast, residuals,
            split, model, model_group_name, group
        """
        # Use fitted values directly as 'forecast' — combine_first returns
        # actuals when they have no NaN, which is always the case for training data.
        forecast_values = np.array(fitted)

        df = pd.DataFrame(
            {
                "date": dates if dates is not None else np.arange(len(actuals)),
                "actuals": actuals,
                "fitted": fitted,
                "forecast": forecast_values,
                "residuals": residuals if residuals is not None else actuals - fitted,
                "split": split,
            }
        )

        df["model"] = model_name
        df["model_group_name"] = model_group_name
        df["group"] = group

        return df

    def _build_stats_df(
        self,
        metrics_dict: Dict[str, float],
        split: str = "train",
        model_name: str = "",
        model_group_name: str = "",
        group: str = "global",
    ) -> pd.DataFrame:
        """Build standardized stats DataFrame in long format.

        Args:
            metrics_dict: Dictionary of metric_name -> value
            split: Data split identifier
            model_name: Model name for metadata column
            model_group_name: Model group name for metadata column
            group: Group identifier

        Returns:
            DataFrame with columns: metric, value, split, model, model_group_name, group
        """
        rows = []
        for metric_name, value in metrics_dict.items():
            rows.append(
                {
                    "metric": metric_name,
                    "value": value,
                    "split": split,
                }
            )

        df = pd.DataFrame(rows)
        df["model"] = model_name
        df["model_group_name"] = model_group_name
        df["group"] = group

        return df
