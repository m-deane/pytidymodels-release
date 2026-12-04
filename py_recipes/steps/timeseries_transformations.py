"""
Time series transformation steps.

Provides advanced time series transformations including anomaly detection,
stationarity transformations, detrending, and deseasonalization.
"""

import inspect
import warnings
from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Literal
import pandas as pd
import numpy as np
from ..selectors import resolve_selector, resolve_step_columns
from ._panel_mixin import grouped_transform


def _granger_call_kwargs(grangercausalitytests, **kwargs):
    """Pass ``verbose=False`` only when this statsmodels still accepts it.

    0.15 removed the argument. Older releases print the full test unless
    it is set.
    """
    if "verbose" in inspect.signature(grangercausalitytests).parameters:
        kwargs["verbose"] = False
    return kwargs


def _compute_ordinals(
    dates: pd.Series, train_start: pd.Timestamp, step: pd.Timedelta
) -> np.ndarray:
    """Map timestamps to integer positions on the training grid.

    ``ordinal = round((date - train_start) / step)`` — a deterministic,
    frozen-at-prep mapping so the same calendar date always lands on the same
    grid position whether seen at fit or predict time.
    """
    dt = pd.to_datetime(dates)
    return ((dt - train_start) / step).round().astype("int64").to_numpy()


def _infer_period(seasonal: np.ndarray) -> int:
    """Infer the dominant seasonal period from a seasonal component.

    Returns the lag (>= 2) of maximum autocorrelation, or 1 when no clear
    seasonality is present (used only to reconstruct bounds for out-of-sample
    dates; in-sample bounds are looked up exactly).
    """
    s = np.asarray(seasonal, dtype=float)
    s = s[~np.isnan(s)]
    n = len(s)
    if n < 4:
        return 1
    s = s - s.mean()
    if np.allclose(s, 0):
        return 1
    best_lag, best_corr = 1, -np.inf
    for lag in range(2, n // 2 + 1):
        a, b = s[:-lag], s[lag:]
        if a.std() == 0 or b.std() == 0:
            continue
        corr = np.corrcoef(a, b)[0, 1]
        if np.isfinite(corr) and corr > best_corr:
            best_corr, best_lag = corr, lag
    return best_lag if best_corr > 0.3 else 1


def _seasonal_profile(ordinals: np.ndarray, seasonal: np.ndarray, period: int) -> np.ndarray:
    """Average seasonal value at each phase (ordinal % period)."""
    profile = np.zeros(period, dtype=float)
    seasonal = np.asarray(seasonal, dtype=float)
    for phase in range(period):
        mask = (ordinals % period == phase) & ~np.isnan(seasonal)
        if mask.any():
            profile[phase] = seasonal[mask].mean()
    return profile


def _resolve_breakpoint_indices(bp: Union[int, List[int]], n: int) -> List[int]:
    """Resolve `breakpoints` (an int count, or an explicit list of positions)
    into sorted interior row-position indices within ``(0, n)``.

    An int ``N`` splits the series into ``N + 1`` roughly evenly sized
    segments (matches the docstring's "int = number of breakpoints").
    """
    if isinstance(bp, (int, np.integer)):
        if bp <= 0:
            return []
        raw = (round(k * n / (bp + 1)) for k in range(1, int(bp) + 1))
    else:
        raw = (int(p) for p in bp)
    return sorted({idx for idx in raw if 0 < idx < n})


def _fit_trend_segments(x: np.ndarray, y: np.ndarray, bp_indices: List[int]) -> List[tuple]:
    """Fit one OLS line per segment defined by interior breakpoints.

    Returns a list of ``(start, end, slope, intercept)`` tuples, frozen at fit
    time — bake() only ever evaluates these lines, it never refits.
    """
    bounds = [0] + list(bp_indices) + [len(x)]
    segments = []
    for start, end in zip(bounds[:-1], bounds[1:]):
        seg_x, seg_y = x[start:end], y[start:end]
        if len(seg_x) >= 2:
            slope, intercept = np.polyfit(seg_x, seg_y, 1)
        elif len(seg_y):
            slope, intercept = 0.0, float(seg_y.mean())
        else:
            slope, intercept = 0.0, 0.0
        segments.append((float(start), float(end), float(slope), float(intercept)))
    return segments


def _eval_trend_segments(positions: np.ndarray, segments: List[tuple]) -> np.ndarray:
    """Evaluate frozen per-segment lines at arbitrary positions.

    Positions before the first segment use its line (backward extension);
    positions at/after the last segment's end use ITS line (forward
    extension) — this is how out-of-sample rows continue the trend without
    ever refitting on the batch being baked.
    """
    positions = np.asarray(positions, dtype=float)
    starts = np.array([s[0] for s in segments])
    slopes = np.array([s[2] for s in segments])
    intercepts = np.array([s[3] for s in segments])
    seg_idx = np.searchsorted(starts, positions, side="right") - 1
    seg_idx = np.clip(seg_idx, 0, len(segments) - 1)
    return slopes[seg_idx] * positions + intercepts[seg_idx]


def _find_date_source(data: pd.DataFrame):
    """Auto-detect a datetime index or column, returning something that can
    be reduced to per-row dates via ``.loc``/direct use. Returns None if no
    datetime info is present. Shared by steps with no fixed date_column param.
    """
    if isinstance(data.index, pd.DatetimeIndex):
        return data.index
    for c in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[c]):
            return pd.to_datetime(data[c])
    return None


def _rows_dates(date_source, index: pd.Index) -> Optional[pd.DatetimeIndex]:
    """Reduce a date source (DatetimeIndex or datetime Series) to the dates
    for `index`, as a DatetimeIndex."""
    if date_source is None:
        return None
    if isinstance(date_source, pd.DatetimeIndex):
        return pd.DatetimeIndex(index)
    return pd.DatetimeIndex(date_source.loc[index].to_numpy())


@dataclass
class StepCleanAnomalies:
    """
    Detect and clean anomalies in time series data.

    Uses pytimetk's anomalize function to detect anomalies using STL decomposition
    or Twitter's AnomalyDetection algorithm, then cleans them using various strategies.

    Parameters
    ----------
    date_column : str
        Name of the date/time column
    value_columns : selector, optional
        Which columns to check for anomalies. If None, uses all numeric columns
    period : int, optional
        Seasonal period for decomposition (auto-detected if None)
    trend : int, optional
        Trend window for STL decomposition (auto-detected if None)
    method : str, default='stl'
        Anomaly detection method: 'stl' or 'twitter'
    decomp : str, default='additive'
        Decomposition type: 'additive' or 'multiplicative'
    clean : str, default='min_max'
        Cleaning method: 'min_max' (replace with min/max) or 'linear' (interpolate)
    iqr_alpha : float, default=0.05
        Alpha for IQR anomaly detection (lower = more sensitive)
    clean_alpha : float, default=0.75
        Cleaning strength (0-1, higher = more aggressive cleaning)
    max_anomalies : float, default=0.2
        Maximum proportion of data that can be anomalies (0-1)
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_clean_anomalies
    >>>
    >>> # Clean anomalies in sales data using STL decomposition
    >>> rec = recipe().step_clean_anomalies(
    ...     date_column='date',
    ...     value_columns=['sales', 'revenue'],
    ...     method='stl',
    ...     clean='min_max'
    ... )
    >>>
    >>> # More aggressive anomaly detection
    >>> rec = recipe().step_clean_anomalies(
    ...     date_column='date',
    ...     iqr_alpha=0.01,  # More sensitive
    ...     clean_alpha=0.9   # More aggressive cleaning
    ... )

    Notes
    -----
    - Requires regular time series (consistent frequency)
    - Uses STL decomposition to separate trend, seasonal, and remainder
    - Anomalies detected in remainder component
    - Original data preserved; cleaned values returned
    - Works on grouped data (multiple time series)
    """

    date_column: str
    value_columns: Union[None, str, List[str], Callable] = None
    period: Optional[int] = None
    trend: Optional[int] = None
    method: str = "stl"
    decomp: str = "additive"
    clean: str = "min_max"
    iqr_alpha: float = 0.05
    clean_alpha: float = 0.75
    max_anomalies: float = 0.2
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _anomaly_info: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)
    # Per-column anomaly model LEARNED on the training frame (anti-leakage):
    # frozen recomposed bounds keyed by training-grid ordinal, plus a
    # seasonal-profile / linear-trend reconstruction for out-of-sample dates.
    _frozen_models: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        valid_methods = ["stl", "twitter"]
        if self.method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got {self.method}")

        valid_decomp = ["additive", "multiplicative"]
        if self.decomp not in valid_decomp:
            raise ValueError(f"decomp must be one of {valid_decomp}, got {self.decomp}")

        valid_clean = ["min_max", "linear"]
        if self.clean not in valid_clean:
            raise ValueError(f"clean must be one of {valid_clean}, got {self.clean}")

        if not (0 < self.iqr_alpha < 1):
            raise ValueError(f"iqr_alpha must be in (0, 1), got {self.iqr_alpha}")

        if not (0 < self.clean_alpha <= 1):
            raise ValueError(f"clean_alpha must be in (0, 1], got {self.clean_alpha}")

        if not (0 < self.max_anomalies <= 1):
            raise ValueError(f"max_anomalies must be in (0, 1], got {self.max_anomalies}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by identifying anomaly detection parameters."""
        if self.skip or not training:
            return self

        # Verify date column exists
        if self.date_column not in data.columns:
            raise ValueError(f"Date column '{self.date_column}' not found in data")

        # Resolve value columns
        if self.value_columns is None:
            # Default to numeric PREDICTORS (outcome excluded) with the
            # univariate all_numeric() fallback — anomaly cleaning is a
            # feature-engineering transform and must not rewrite the target
            # (outcome leak). The date column is stripped below.
            value_cols = [c for c in resolve_step_columns(None, data) if c != self.date_column]
        elif isinstance(self.value_columns, str):
            value_cols = [self.value_columns]
        elif callable(self.value_columns):
            value_cols = list(resolve_step_columns(self.value_columns, data))
        else:
            value_cols = list(self.value_columns)

        # Remove date column if accidentally included
        value_cols = [c for c in value_cols if c != self.date_column]

        if len(value_cols) == 0:
            raise ValueError("No value columns to check for anomalies after resolving selector")

        # Store configuration
        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._anomaly_info = {
            "period": self.period,
            "trend": self.trend,
            "method": self.method,
            "decomp": self.decomp,
            "clean": self.clean,
            "iqr_alpha": self.iqr_alpha,
            "clean_alpha": self.clean_alpha,
            "max_anomalies": self.max_anomalies,
        }

        # Learn the anomaly model on the TRAINING frame ONCE and FREEZE it
        # (anti-leakage C1, 2026-06-23). The previous implementation learned
        # nothing here and re-ran tk.anomalize on whatever batch bake() received,
        # so a test/forecast point's cleaned value depended on the OTHER rows in
        # that batch and on thresholds re-derived from test data — train/test
        # leakage, and not point-in-time safe (two-sided STL). We now decompose
        # the training series, freeze the recomposed bounds per training-grid
        # ordinal, and store a seasonal-profile + linear-trend reconstruction so
        # bake() can apply FIXED bounds to any new dates.
        prepared._frozen_models = prepared._learn_models(data, value_cols)
        prepared._is_prepared = True

        return prepared

    def _learn_models(self, data: pd.DataFrame, value_cols: List[str]) -> Dict[str, Any]:
        """Decompose the training series per column and freeze its anomaly bounds."""
        try:
            import pytimetk as tk
        except ImportError as exc:
            raise ImportError(
                "pytimetk is required for step_clean_anomalies. "
                "Install it with: pip install pytimetk"
            ) from exc

        info = self._anomaly_info
        dates_all = pd.to_datetime(data[self.date_column])
        train_start = dates_all.min()
        sorted_diffs = dates_all.sort_values().diff().dropna()
        step = sorted_diffs.median() if len(sorted_diffs) else pd.Timedelta(days=1)
        if pd.isna(step) or step == pd.Timedelta(0):
            step = pd.Timedelta(days=1)

        models: Dict[str, Any] = {"__grid__": {"train_start": train_start, "step": step}}

        for col in value_cols:
            if col not in data.columns:
                continue
            series = data[col]
            if series.isna().all() or series.notna().sum() < 3:
                continue

            try:
                res = tk.anomalize(
                    data=data[[self.date_column, col]].copy(),
                    date_column=self.date_column,
                    value_column=col,
                    period=info["period"],
                    trend=info["trend"],
                    method=info["method"],
                    decomp=info["decomp"],
                    clean=info["clean"],
                    iqr_alpha=info["iqr_alpha"],
                    clean_alpha=info["clean_alpha"],
                    max_anomalies=info["max_anomalies"],
                    bind_data=True,
                )
            except Exception as e:  # insufficient/irregular data, etc.
                warnings.warn(
                    f"[step_clean_anomalies] anomaly model could not be learned for "
                    f"column '{col}': {e}. The column will be passed through unchanged."
                )
                continue

            if "recomposed_l1" not in res.columns or "recomposed_l2" not in res.columns:
                continue

            res_dates = pd.to_datetime(res[self.date_column])
            ordinals = _compute_ordinals(res_dates, train_start, step)
            l1 = res["recomposed_l1"].to_numpy(dtype=float)
            l2 = res["recomposed_l2"].to_numpy(dtype=float)

            bounds_by_ordinal = {
                int(o): (float(a), float(b))
                for o, a, b in zip(ordinals, l1, l2)
                if np.isfinite(a) and np.isfinite(b)
            }

            seasonal = (
                res["seasonal"].to_numpy(dtype=float)
                if "seasonal" in res.columns
                else np.zeros(len(res))
            )
            trend = (
                res["trend"].to_numpy(dtype=float) if "trend" in res.columns else np.zeros(len(res))
            )
            period = self.period if (self.period and self.period >= 2) else _infer_period(seasonal)
            period = max(int(period), 1)
            profile = _seasonal_profile(ordinals, seasonal, period)

            finite = np.isfinite(trend)
            if finite.sum() >= 2:
                slope, intercept = np.polyfit(ordinals[finite], trend[finite], 1)
            else:
                slope = 0.0
                intercept = float(np.nanmean(trend)) if finite.any() else 0.0

            band_med = np.nanmedian(l2 - l1)
            half_width = float(band_med) / 2.0 if np.isfinite(band_med) else 0.0

            models[col] = {
                "bounds_by_ordinal": bounds_by_ordinal,
                "period": period,
                "seasonal_profile": profile,
                "slope": float(slope),
                "intercept": float(intercept),
                "half_width": half_width,
            }

        return models

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Clean anomalies using the FROZEN training model (anti-leakage).

        Bounds learned on the training frame are looked up per row by
        training-grid ordinal; out-of-sample dates reconstruct bounds from the
        frozen seasonal profile + linear trend. Observed values are winsorized
        to ``[l1, l2]`` and are NEVER re-derived from the incoming batch, so a
        row's cleaned value never depends on the other rows present at bake time.
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        if self.skip:
            return data

        if self.date_column not in data.columns:
            raise ValueError(f"Date column '{self.date_column}' not found in data")

        models = self._frozen_models or {}
        grid = models.get("__grid__")
        cols_to_clean = [c for c in self._selected_columns if c in data.columns and c in models]
        if not cols_to_clean or grid is None:
            return data

        data = data.copy()
        ordinals = _compute_ordinals(data[self.date_column], grid["train_start"], grid["step"])

        for col in cols_to_clean:
            model = models[col]
            bounds = model["bounds_by_ordinal"]
            period = model["period"]
            profile = model["seasonal_profile"]
            slope = model["slope"]
            intercept = model["intercept"]
            half_width = model["half_width"]

            values = data[col].to_numpy(dtype=float)
            cleaned = values.copy()
            for i, o in enumerate(ordinals):
                v = values[i]
                if not np.isfinite(v):
                    continue
                key = int(o)
                if key in bounds:
                    lo, hi = bounds[key]
                else:
                    # reconstruct frozen bounds for an unseen date
                    expected = slope * key + intercept + profile[key % period]
                    lo, hi = expected - half_width, expected + half_width
                if v < lo:
                    cleaned[i] = lo
                elif v > hi:
                    cleaned[i] = hi
            data[col] = cleaned

        return data


@dataclass
class StepStationary:
    """
    Transform time series to make it stationary.

    Applies differencing and/or transformations to achieve stationarity, verified by
    Augmented Dickey-Fuller (ADF) test and optionally KPSS test.

    Parameters
    ----------
    columns : selector, optional
        Which columns to transform. If None, uses all numeric columns
    max_diff : int, default=2
        Maximum number of differencing operations (1 or 2)
    test : str, default='adf'
        Stationarity test: 'adf' (Augmented Dickey-Fuller), 'kpss', or 'both'
    alpha : float, default=0.05
        Significance level for stationarity test
    seasonal_diff : bool, default=False
        Apply seasonal differencing before regular differencing
    seasonal_period : int, optional
        Seasonal period for seasonal differencing (required if seasonal_diff=True)
    group_by : str or list of str, optional
        Panel/group identifier column(s). When given, seasonal and regular
        differencing in bake() are computed within each group so the window
        resets at each series boundary (no cross-series leakage on stacked
        panel data). Default None reproduces the original behavior exactly.
        Note: the per-column differencing order is still determined once over
        the full (ungrouped) training column in prep().
    suffix : str, optional, default="_diff"
        The differenced result is stored in a new column
        (``<original>_diff``) so the source column is preserved and the
        transformation remains invertible. Differencing is a value-changing
        transform, so the default is non-destructive. Set ``suffix=None`` to
        overwrite the source column in place (legacy behavior).
    keep_original : bool, default=True
        Only meaningful when ``suffix`` is not None. If ``False``, the
        original undifferenced column is dropped after the new column is
        created.
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_stationary
    >>>
    >>> # Make time series stationary with ADF test
    >>> rec = recipe().step_stationary(
    ...     columns=['sales', 'revenue'],
    ...     max_diff=2,
    ...     test='adf'
    ... )
    >>>
    >>> # Seasonal differencing for monthly data
    >>> rec = recipe().step_stationary(
    ...     seasonal_diff=True,
    ...     seasonal_period=12,
    ...     max_diff=1
    ... )
    >>>
    >>> # Panel data: difference within each series
    >>> rec = recipe().step_stationary(
    ...     columns=['sales'],
    ...     group_by='store_id'
    ... )

    Notes
    -----
    - Applies differencing: x'(t) = x(t) - x(t-1)
    - Tests stationarity after each differencing
    - Stops when stationary or max_diff reached
    - ADF test: H0 = non-stationary (reject if p < alpha)
    - KPSS test: H0 = stationary (reject if p < alpha)
    - Missing values introduced by differencing are handled
    """

    columns: Union[None, str, List[str], Callable] = None
    max_diff: int = 2
    test: str = "adf"
    alpha: float = 0.05
    seasonal_diff: bool = False
    seasonal_period: Optional[int] = None
    group_by: Union[None, str, List[str]] = None
    suffix: Optional[str] = "_diff"
    keep_original: bool = True
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _diff_orders: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _seasonal_diff_applied: Dict[str, bool] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        if self.max_diff not in [1, 2]:
            raise ValueError(f"max_diff must be 1 or 2, got {self.max_diff}")

        valid_tests = ["adf", "kpss", "both"]
        if self.test not in valid_tests:
            raise ValueError(f"test must be one of {valid_tests}, got {self.test}")

        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        if self.seasonal_diff and self.seasonal_period is None:
            raise ValueError("seasonal_period required when seasonal_diff=True")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by determining differencing order for each column."""
        if self.skip or not training:
            return self

        # Resolve columns
        if self.columns is None:
            # Default to numeric PREDICTORS (outcome excluded) with the
            # univariate all_numeric() fallback — a stationarity transform on
            # the target would leak it in the multivariate case.
            value_cols = list(resolve_step_columns(None, data))
            # When defaulting, never difference the grouping id column(s) --
            # they identify series, they are not signals.
            group_cols = self._group_cols()
            if group_cols:
                value_cols = [c for c in value_cols if c not in group_cols]
        elif isinstance(self.columns, str):
            value_cols = [self.columns]
        elif callable(self.columns):
            value_cols = list(resolve_step_columns(self.columns, data))
        else:
            value_cols = list(self.columns)

        if len(value_cols) == 0:
            raise ValueError("No columns to transform after resolving selector")

        diff_orders = {}
        seasonal_diff_applied = {}

        # Determine differencing order for each column
        for col in value_cols:
            # Get non-null values
            series = data[col].dropna()

            if len(series) < 20:
                # Not enough data for reliable test
                diff_orders[col] = 1  # Apply first difference by default
                seasonal_diff_applied[col] = False
                continue

            current_series = series.copy()
            current_order = 0

            # Apply seasonal differencing if requested
            if self.seasonal_diff and self.seasonal_period:
                current_series = current_series.diff(self.seasonal_period).dropna()
                seasonal_diff_applied[col] = True
            else:
                seasonal_diff_applied[col] = False

            # Test for stationarity and difference until stationary or max_diff reached
            for d in range(self.max_diff + 1):
                if len(current_series) < 20:
                    break

                # Test stationarity
                is_stationary = self._is_stationary(current_series, self.test, self.alpha)

                if is_stationary:
                    current_order = d
                    break

                # Apply differencing
                if d < self.max_diff:
                    current_series = current_series.diff().dropna()
            else:
                # Max diff reached
                current_order = self.max_diff

            diff_orders[col] = current_order

        # Create prepared instance
        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._diff_orders = diff_orders
        prepared._seasonal_diff_applied = seasonal_diff_applied
        prepared._is_prepared = True

        return prepared

    def _group_cols(self) -> List[str]:
        """Return group_by as a list of column names (empty list if None)."""
        if self.group_by is None:
            return []
        if isinstance(self.group_by, str):
            return [self.group_by] if self.group_by else []
        return [c for c in self.group_by if c]

    def _is_stationary(self, series: pd.Series, test: str, alpha: float) -> bool:
        """Test if series is stationary."""
        from statsmodels.tsa.stattools import adfuller, kpss

        try:
            if test == "adf":
                # ADF test: H0 = non-stationary
                result = adfuller(series, autolag="AIC")
                p_value = result[1]
                return p_value < alpha  # Reject H0 if p < alpha (stationary)

            elif test == "kpss":
                # KPSS test: H0 = stationary
                result = kpss(series, regression="c", nlags="auto")
                p_value = result[1]
                return p_value >= alpha  # Don't reject H0 if p >= alpha (stationary)

            elif test == "both":
                # Both tests must agree
                adf_result = adfuller(series, autolag="AIC")
                kpss_result = kpss(series, regression="c", nlags="auto")
                adf_stationary = adf_result[1] < alpha
                kpss_stationary = kpss_result[1] >= alpha
                return adf_stationary and kpss_stationary

        except Exception as e:
            warnings.warn(f"Stationarity test failed, assuming non-stationary: {e}")
            return False

        return False

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply differencing to new data.

        When ``suffix`` is set (the default ``"_diff"``), new columns are
        created (e.g. ``value_diff``) so the original column is preserved and
        the transformation remains invertible.  When ``suffix`` is ``None``,
        the source column is overwritten in place (legacy behavior).
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        if self.skip:
            return data

        # F-021: prep() recorded that this step applies to self._selected_columns.
        # If any are missing at bake/forge time we must NOT silently skip them --
        # that creates a strict-prep / silent-bake asymmetry and train/serve
        # skew. Fail loudly instead.
        missing = [c for c in self._selected_columns if c not in data.columns]
        if missing:
            raise ValueError(
                f"Column(s) {missing} not found in data at bake time. "
                f"step_stationary was prepared with these columns present; "
                f"they must also be present when applying the recipe to new data."
            )

        cols_to_transform = list(self._selected_columns)

        if len(cols_to_transform) == 0:
            return data

        # Transform
        data = data.copy()

        for col in cols_to_transform:
            # Determine destination column name
            dest_col = f"{col}{self.suffix}" if self.suffix else col

            # When writing to a new column, seed it from the original first
            if self.suffix:
                data[dest_col] = data[col].copy()

            # Apply seasonal differencing if used in prep. Route through
            # grouped_transform so panel series are differenced independently
            # (group_by=None reproduces the plain .diff() behavior).
            if self._seasonal_diff_applied.get(col, False) and self.seasonal_period:
                data[dest_col] = grouped_transform(
                    data,
                    dest_col,
                    lambda s: s.diff(self.seasonal_period),
                    self.group_by,
                )

            # Apply regular differencing
            diff_order = self._diff_orders[col]
            for _ in range(diff_order):
                data[dest_col] = grouped_transform(
                    data, dest_col, lambda s: s.diff(), self.group_by
                )

            # Optionally drop the original column when writing to a new one
            if self.suffix and not self.keep_original:
                data = data.drop(columns=[col])

        return data


@dataclass
class StepDeseasonalize:
    """
    Remove seasonal component from time series.

    Uses seasonal decomposition (additive or multiplicative) to extract and remove
    the seasonal component, leaving trend + residual.

    Parameters
    ----------
    columns : selector, optional
        Which columns to deseasonalize. If None, uses all numeric columns
    period : int, optional
        Seasonal period (e.g., 12 for monthly data with yearly seasonality).
        Auto-detected if None.
    model : str, default='additive'
        Decomposition model: 'additive' or 'multiplicative'
    method : str, default='stl'
        Decomposition method: 'stl' (robust) or 'classical'
    extrapolate_trend : int, default=0
        Number of points to extrapolate trend at beginning/end
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_deseasonalize
    >>>
    >>> # Remove monthly seasonality (period=12)
    >>> rec = recipe().step_deseasonalize(
    ...     columns=['sales'],
    ...     period=12,
    ...     model='additive'
    ... )
    >>>
    >>> # Use STL for robust decomposition
    >>> rec = recipe().step_deseasonalize(
    ...     period=7,  # Weekly seasonality
    ...     method='stl'
    ... )

    Notes
    -----
    - Additive model: y = trend + seasonal + residual
      Deseasonalized: y - seasonal = trend + residual
    - Multiplicative model: y = trend * seasonal * residual
      Deseasonalized: y / seasonal = trend * residual
    - STL is more robust to outliers than classical decomposition
    - Requires at least 2 full seasonal periods of data
    """

    columns: Union[None, str, List[str], Callable] = None
    period: Optional[int] = None
    model: str = "additive"
    method: str = "stl"
    extrapolate_trend: int = 0
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _seasonal_components: Dict[str, pd.Series] = field(default_factory=dict, init=False, repr=False)
    _seasonal_patterns: Dict[str, np.ndarray] = field(default_factory=dict, init=False, repr=False)
    _periods: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        valid_models = ["additive", "multiplicative"]
        if self.model not in valid_models:
            raise ValueError(f"model must be one of {valid_models}, got {self.model}")

        valid_methods = ["stl", "classical"]
        if self.method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got {self.method}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by computing seasonal components.

        Stores seasonal patterns indexed by position-within-period
        (e.g., month number for monthly seasonality) for date-based
        alignment during bake().
        """
        if self.skip or not training:
            return self

        from statsmodels.tsa.seasonal import seasonal_decompose, STL

        # Resolve columns
        if self.columns is None:
            # Default to numeric PREDICTORS (outcome excluded) with the
            # univariate all_numeric() fallback — deseasonalizing the target
            # would leak it in the multivariate case.
            value_cols = list(resolve_step_columns(None, data))
        elif isinstance(self.columns, str):
            value_cols = [self.columns]
        elif callable(self.columns):
            value_cols = list(resolve_step_columns(self.columns, data))
        else:
            value_cols = list(self.columns)

        if len(value_cols) == 0:
            raise ValueError("No columns to deseasonalize after resolving selector")

        # Locate a datetime column/index (mirrors bake()'s lookup) so the
        # stored pattern can be keyed by calendar phase rather than by
        # position-in-training-order. Without this, `pattern[0]` is whichever
        # phase the training data happens to start on (e.g. July), while
        # bake() always looks up `pattern[month - 1]` (Jan=0) — corrupting
        # (often amplifying) the seasonal signal whenever training data does
        # not start at phase 0 of the cycle.
        date_source = _find_date_source(data)

        seasonal_components = {}
        seasonal_patterns = {}
        periods = {}

        # Decompose each column
        for col in value_cols:
            series = data[col].dropna()

            if len(series) < 20:
                # Not enough data
                continue

            # Determine period
            if self.period is not None:
                period = self.period
            else:
                # Auto-detect period (simplified)
                period = self._detect_period(series)

            # Need at least 2 full periods
            if len(series) < 2 * period:
                continue

            try:
                if self.method == "stl":
                    # STL decomposition
                    stl = STL(series, period=period, seasonal=13)
                    result = stl.fit()
                    seasonal = result.seasonal
                else:
                    # Classical decomposition
                    result = seasonal_decompose(
                        series,
                        model=self.model,
                        period=period,
                        extrapolate_trend=self.extrapolate_trend,
                    )
                    seasonal = result.seasonal

                seasonal_components[col] = seasonal

                # Resolve the calendar phase (0-indexed) of each training row
                # using the EXACT same convention bake() uses to look up the
                # pattern, so the two stay aligned regardless of where
                # training data starts within the cycle.
                row_dates = _rows_dates(date_source, seasonal.index)

                if row_dates is not None and period == 12:
                    phases = (row_dates.month - 1) % period
                elif row_dates is not None and period == 7:
                    phases = row_dates.dayofweek % period
                elif row_dates is not None and period == 4:
                    phases = (row_dates.quarter - 1) % period
                elif row_dates is not None and period == 52:
                    phases = (row_dates.isocalendar().week.to_numpy() - 1) % period
                else:
                    # No usable date info, or a period without defined
                    # calendar semantics: fall back to the previous
                    # positional convention (matches bake()'s own generic
                    # fallback, which is anchored to sequential position).
                    phases = None

                if phases is not None:
                    pattern = _seasonal_profile(np.asarray(phases), seasonal.values, period)
                else:
                    pattern = seasonal.values[:period]

                seasonal_patterns[col] = pattern
                periods[col] = period

            except Exception as e:
                warnings.warn(f"Seasonal decomposition failed for column '{col}': {e}")
                continue

        # Create prepared instance
        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._seasonal_components = seasonal_components
        prepared._seasonal_patterns = seasonal_patterns
        prepared._periods = periods
        prepared._is_prepared = True

        return prepared

    def _detect_period(self, series: pd.Series) -> int:
        """Auto-detect seasonal period (simplified heuristic)."""
        # Use autocorrelation to find dominant period
        # This is a simplified version - for production use more sophisticated methods
        from statsmodels.tsa.stattools import acf

        try:
            # Compute autocorrelation
            acf_values = acf(series.values, nlags=min(len(series) // 2, 50), fft=True)

            # Find first significant peak after lag 1
            for lag in range(2, len(acf_values)):
                if acf_values[lag] > 0.5:  # Significant correlation
                    return lag

            # Default to common periods
            if len(series) >= 24:
                return 12  # Monthly
            elif len(series) >= 14:
                return 7  # Weekly
            else:
                return 4  # Quarterly

        except Exception as e:
            warnings.warn(f"Period detection failed, defaulting to 12: {e}")
            return 12

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove seasonal component from new data.

        Uses date-based alignment: maps each observation to its position
        within the seasonal period using the stored pattern from prep().
        This ensures correct alignment regardless of where the test data
        starts relative to the training data.
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        if self.skip:
            return data

        # Only transform columns that exist in data
        cols_to_transform = [c for c in self._selected_columns if c in data.columns]

        if len(cols_to_transform) == 0:
            return data

        # Try to find a datetime column or index for date-based alignment
        date_series = None
        if isinstance(data.index, pd.DatetimeIndex):
            date_series = data.index
        else:
            for col in data.columns:
                if pd.api.types.is_datetime64_any_dtype(data[col]):
                    date_series = pd.to_datetime(data[col])
                    break

        data = data.copy()

        for col in cols_to_transform:
            if col not in self._seasonal_patterns:
                # No seasonal pattern learned for this column
                continue

            pattern = self._seasonal_patterns[col]
            period = self._periods[col]

            if date_series is not None:
                # Date-based alignment: compute position within period
                # Use ordinal day position modulo period
                positions = np.arange(len(data))
                # Infer which position each date maps to within the seasonal cycle
                # Use the day-of-year, week-of-year, or month depending on period
                if period == 12:
                    # Monthly seasonality: use month (0-indexed)
                    positions = (pd.to_datetime(date_series).dt.month - 1) % period
                elif period == 7:
                    # Weekly seasonality: use day of week (0-indexed)
                    positions = pd.to_datetime(date_series).dt.dayofweek % period
                elif period == 4:
                    # Quarterly seasonality: use quarter (0-indexed)
                    positions = (pd.to_datetime(date_series).dt.quarter - 1) % period
                elif period == 52:
                    # Weekly in yearly context
                    positions = (pd.to_datetime(date_series).isocalendar().week.values - 1) % period
                else:
                    # Generic: use sequential position modulo period
                    # Align to training data start position using first training date
                    if col in self._seasonal_components:
                        train_start_idx = self._seasonal_components[col].index[0]
                        if isinstance(train_start_idx, (pd.Timestamp, np.datetime64)):
                            # Compute offset from training start
                            dt_dates = pd.to_datetime(date_series)
                            if isinstance(train_start_idx, np.datetime64):
                                train_start_idx = pd.Timestamp(train_start_idx)
                            day_offsets = (dt_dates - train_start_idx).dt.days.values
                            positions = day_offsets % period
                        else:
                            positions = np.arange(len(data)) % period
                    else:
                        positions = np.arange(len(data)) % period

                seasonal_values = pattern[positions.astype(int)]
            else:
                # No date column: fall back to index-based repetition
                n_repeats = int(np.ceil(len(data) / period))
                extended = np.tile(pattern, n_repeats)[: len(data)]
                seasonal_values = extended

            # Remove seasonal component
            if self.model == "additive":
                data[col] = data[col] - seasonal_values
            else:  # multiplicative
                # Guard against division by zero
                safe_seasonal = np.where(
                    np.abs(seasonal_values) < np.finfo(float).eps, 1.0, seasonal_values
                )
                data[col] = data[col] / safe_seasonal

        return data


@dataclass
class StepDetrend:
    """
    Remove trend from time series.

    Uses linear or polynomial detrending to remove systematic trend, leaving
    only seasonal and random components.

    Parameters
    ----------
    columns : selector, optional
        Which columns to detrend. If None, uses all numeric columns
    method : str, default='linear'
        Detrending method: 'linear' or 'constant' (mean removal)
    breakpoints : int or list, default=0
        Breakpoints for piecewise linear detrending.
        0 = single line, int = number of breakpoints, list = specific positions
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_detrend
    >>>
    >>> # Simple linear detrending
    >>> rec = recipe().step_detrend(
    ...     columns=['sales', 'revenue'],
    ...     method='linear'
    ... )
    >>>
    >>> # Piecewise linear with 2 breakpoints
    >>> rec = recipe().step_detrend(
    ...     method='linear',
    ...     breakpoints=2
    ... )

    Notes
    -----
    - Linear: Fits line and subtracts it
    - Constant: Subtracts mean (centers data)
    - Piecewise: Multiple linear segments for changing trends
    - Preserves variance structure of detrended data
    - During bake() on test data, the trend line continues from the training
      endpoint using the stored training_length offset
    """

    columns: Union[None, str, List[str], Callable] = None
    method: Literal["linear", "constant"] = "linear"
    breakpoints: Union[int, List[int]] = 0
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _trend_params: Dict[str, Dict] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        valid_methods = ["linear", "constant"]
        if self.method not in valid_methods:
            raise ValueError(f"method must be one of {valid_methods}, got {self.method}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by fitting trend."""
        if self.skip or not training:
            return self

        # Resolve columns
        if self.columns is None:
            # Default to numeric PREDICTORS (outcome excluded) with the
            # univariate all_numeric() fallback — detrending the target would
            # leak it in the multivariate case.
            value_cols = list(resolve_step_columns(None, data))
        elif isinstance(self.columns, str):
            value_cols = [self.columns]
        elif callable(self.columns):
            value_cols = list(resolve_step_columns(self.columns, data))
        else:
            value_cols = list(self.columns)

        if len(value_cols) == 0:
            raise ValueError("No columns to detrend after resolving selector")

        # Anchor the trend to actual dates (when available) rather than to
        # batch length. Without this, bake() cannot tell "a test batch that
        # happens to be exactly as long as training" apart from "the training
        # data itself" — it silently mis-detrended the former using the
        # zero-offset training line. A date-anchored ordinal is unambiguous:
        # the same calendar date always maps to the same grid position
        # whether seen at fit or predict time.
        date_source = _find_date_source(data)
        train_start = step = None
        if date_source is not None:
            all_dates = pd.to_datetime(
                pd.Series(date_source) if isinstance(date_source, pd.DatetimeIndex) else date_source
            )
            sorted_diffs = all_dates.sort_values().diff().dropna()
            step = sorted_diffs.median() if len(sorted_diffs) else pd.Timedelta(days=1)
            if pd.isna(step) or step == pd.Timedelta(0):
                step = pd.Timedelta(days=1)
            train_start = all_dates.min()

        trend_params = {}

        # Fit trend for each column
        for col in value_cols:
            series = data[col].dropna()

            if len(series) < 3:
                continue

            # Determine breakpoints
            if isinstance(self.breakpoints, int):
                bp = self.breakpoints
            else:
                bp = list(self.breakpoints)

            # Store parameters for this column, including training_length
            # so bake() can fall back to the (dateless) length heuristic
            trend_params[col] = {
                "method": self.method,
                "breakpoints": bp,
                "length": len(series),
                "training_length": len(data),
                "train_start": train_start,
                "step": step,
            }

            # For linear trend, fit per-segment lines ONCE here and freeze
            # them — bake() only ever evaluates these lines, it never refits
            # on whatever batch (including test data) it is passed. This
            # applies uniformly to the single-line (bp=0) and piecewise
            # cases: bp=0 simply yields one segment spanning the whole
            # training range.
            if self.method == "linear":
                x = np.arange(len(series), dtype=float)
                y = series.values.astype(float)
                bp_indices = _resolve_breakpoint_indices(bp, len(series))
                trend_params[col]["segments"] = _fit_trend_segments(x, y, bp_indices)

            elif self.method == "constant":
                # Store mean
                trend_params[col]["mean"] = series.mean()

        # Create prepared instance
        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._trend_params = trend_params
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove trend from new data using the FROZEN per-segment lines
        fitted at prep() time — never refit on the batch being baked."""
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        if self.skip:
            return data

        # Only transform columns that exist in data
        cols_to_transform = [c for c in self._selected_columns if c in data.columns]

        if len(cols_to_transform) == 0:
            return data

        # Transform
        data = data.copy()
        date_source = _find_date_source(data)

        for col in cols_to_transform:
            if col not in self._trend_params:
                continue

            params = self._trend_params[col]
            series = data[col].values
            training_length = params.get("training_length", params.get("length", 0))

            if params["method"] == "linear":
                train_start, step = params.get("train_start"), params.get("step")
                row_dates = (
                    _rows_dates(date_source, data.index) if train_start is not None else None
                )

                if row_dates is not None:
                    # Date-anchored: the same calendar date always maps to
                    # the same grid position, so a same-length batch that is
                    # genuinely a different date range is never confused
                    # with the training data itself.
                    positions = _compute_ordinals(row_dates, train_start, step)
                elif len(series) == training_length:
                    # No date info to anchor to — fall back to the previous
                    # length heuristic (ambiguous for same-length OOS
                    # batches, but no worse than before for undated data).
                    positions = np.arange(len(series))
                else:
                    positions = np.arange(training_length, training_length + len(series))

                trend = _eval_trend_segments(positions, params["segments"])
                data[col] = series - trend

            elif params["method"] == "constant":
                # Subtract mean
                data[col] = series - params["mean"]

        return data


@dataclass
class StepHStat:
    """
    Detect interactions using Friedman's H-statistic.

    Fits a gradient boosting model and computes Friedman's pairwise H-statistic
    (Friedman & Popescu, 2008) for each candidate feature pair from the model's
    partial-dependence functions. The H-statistic measures the *fraction* of a
    pair's joint variation that is attributable to their interaction (rather than
    their additive marginal effects), so it directly quantifies interaction
    strength.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable
    columns : selector, optional
        Which columns to check for interactions. If None, uses all numeric columns except outcome
    top_n : int, default=10
        Number of top interactions to keep
    threshold : float, optional
        H-statistic threshold (keep interactions above this value)
    n_estimators : int, default=100
        Number of trees in gradient boosting
    max_depth : int, default=5
        Maximum tree depth
    grid_resolution : int, default=20
        Number of grid points per feature used when evaluating partial
        dependence. Higher values give a more accurate H-statistic at higher
        compute cost.
    sample_size : int, optional
        If set, partial dependence is evaluated on a random subsample of at most
        this many rows (sampled with ``random_state``) to bound compute cost on
        large frames. ``None`` (default) uses all rows.
    random_state : int, optional
        Random state for reproducibility
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_h_stat
    >>>
    >>> # Find top 10 interactions
    >>> rec = recipe().step_h_stat(
    ...     outcome='target',
    ...     top_n=10
    ... )
    >>>
    >>> # Use threshold instead of top_n
    >>> rec = recipe().step_h_stat(
    ...     outcome='target',
    ...     threshold=0.1
    ... )

    Notes
    -----
    - Implements the *real* pairwise H-statistic via
      :func:`sklearn.inspection.partial_dependence`. For features j and k::

          H_jk^2 = sum_i [ PD_jk(x_i) - PD_j(x_i) - PD_k(x_i) ]^2
                   / sum_i [ PD_jk(x_i) ]^2

      where all partial-dependence terms are mean-centered. H ranges from 0 (no
      interaction; the joint effect is purely additive) to ~1 (strong
      interaction). The stored value is H = sqrt(max(H_jk^2, 0)).
    - When the denominator is ~0 (a pair with negligible joint effect) the
      H-statistic is defined as 0 — there is no interaction to detect.
    - Creates interaction features: x1 * x2 for detected pairs
    - Computational cost increases with the number of feature pairs and
      ``grid_resolution``.

    References
    ----------
    Friedman, J. H. & Popescu, B. E. (2008). "Predictive learning via rule
    ensembles." Annals of Applied Statistics, 2(3), 916-954.
    """

    # ARCH-02: declared supervised contract (read by py_workflows). Plain
    # (non-annotated) class attribute so @dataclass does not treat it as a field.
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    top_n: int = 10
    threshold: Optional[float] = None
    n_estimators: int = 100
    max_depth: int = 5
    grid_resolution: int = 20
    sample_size: Optional[int] = None
    random_state: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _interactions: List[tuple] = field(default_factory=list, init=False, repr=False)
    _h_statistics: Dict[tuple, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by identifying important interactions."""
        if self.skip or not training:
            return self

        from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
        from sklearn.inspection import partial_dependence
        from itertools import combinations

        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
        if self.columns is None:
            value_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            value_cols = [self.columns]
        elif callable(self.columns):
            value_cols = resolve_selector(self.columns, data)
        else:
            value_cols = list(self.columns)

        # Remove outcome if accidentally included
        value_cols = [c for c in value_cols if c != self.outcome]

        if len(value_cols) < 2:
            raise ValueError("Need at least 2 columns to detect interactions")

        # Determine if regression or classification
        is_regression = pd.api.types.is_numeric_dtype(y)

        # Fit gradient boosting model
        if is_regression:
            model = GradientBoostingRegressor(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )
        else:
            model = GradientBoostingClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                random_state=self.random_state,
            )

        # Cast to float: sklearn's partial_dependence refuses integer columns
        # ("contains integer data"), and int predictors are common (counts, flags).
        X = data[value_cols].astype(float)
        # Drop rows with missing predictors/outcome so the fit and the
        # partial-dependence evaluation operate on a consistent frame.
        fit_mask = X.notna().all(axis=1) & y.notna()
        X_fit = X[fit_mask]
        y_fit = y[fit_mask]
        if X_fit.shape[0] < 2:
            raise ValueError("Need at least 2 complete rows to detect interactions")
        model.fit(X_fit, y_fit)

        # Evaluate partial dependence on the (optionally subsampled) training
        # frame. The H-statistic is computed against the same sample for all
        # pairs so the centered terms are comparable.
        X_pd = X_fit.reset_index(drop=True)
        if self.sample_size is not None and X_pd.shape[0] > self.sample_size:
            rng = np.random.RandomState(self.random_state)
            sample_idx = rng.choice(X_pd.shape[0], size=self.sample_size, replace=False)
            X_pd = X_pd.iloc[sample_idx].reset_index(drop=True)

        col_index = {c: i for i, c in enumerate(value_cols)}

        def _centered_pd(features):
            """Return mean-centered partial dependence averaged over the sample.

            For a single feature this returns PD_j evaluated at each sample row;
            for a pair it returns PD_jk. ``partial_dependence`` returns values on
            a grid over the requested feature(s); we map each sample row to its
            grid cell (nearest grid point per feature) and read the PD there, so
            the per-row PD terms in Friedman's H share the same support.
            """
            idx = [col_index[f] for f in features]
            pd_result = partial_dependence(
                model,
                X_pd,
                features=idx,
                grid_resolution=self.grid_resolution,
                kind="average",
            )
            # average has shape (1, g1[, g2]); grid_values lists the axis ticks.
            avg = np.asarray(pd_result["average"])[0]
            grid_values = pd_result["grid_values"]

            # Map each sample row to the nearest grid index along each feature.
            cell_idx = []
            for axis, feat in enumerate(features):
                ticks = np.asarray(grid_values[axis])
                col_vals = X_pd[feat].to_numpy()
                # nearest tick index for each row value
                nearest = np.abs(col_vals[:, None] - ticks[None, :]).argmin(axis=1)
                cell_idx.append(nearest)

            if len(features) == 1:
                row_pd = avg[cell_idx[0]]
            else:
                row_pd = avg[cell_idx[0], cell_idx[1]]

            return row_pd - row_pd.mean()

        # Single-feature centered PD (cache; reused across pairs)
        pd_single = {feat: _centered_pd([feat]) for feat in value_cols}

        # Compute the real pairwise Friedman H-statistic for each pair.
        h_statistics = {}
        for feat1, feat2 in combinations(value_cols, 2):
            pd_joint = _centered_pd([feat1, feat2])
            numerator = float(np.sum((pd_joint - pd_single[feat1] - pd_single[feat2]) ** 2))
            denominator = float(np.sum(pd_joint**2))
            if denominator <= 1e-12:
                # Negligible joint effect → no interaction to detect.
                h_sq = 0.0
            else:
                h_sq = numerator / denominator
            # Numerical guard: H^2 is theoretically in [0, 1]; clip tiny
            # negative/over-unity artifacts from finite-grid evaluation.
            h_sq = min(max(h_sq, 0.0), 1.0)
            h_statistics[(feat1, feat2)] = float(np.sqrt(h_sq))

        # Select interactions
        if self.threshold is not None:
            # Use threshold
            selected_interactions = [
                pair for pair, h_val in h_statistics.items() if h_val >= self.threshold
            ]
        else:
            # Use top_n
            sorted_interactions = sorted(h_statistics.items(), key=lambda x: x[1], reverse=True)
            selected_interactions = [pair for pair, _ in sorted_interactions[: self.top_n]]

        # Create prepared instance
        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._interactions = selected_interactions
        prepared._h_statistics = h_statistics
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create interaction features."""
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        if self.skip:
            return data

        # Transform
        data = data.copy()

        # Create interaction features
        for feat1, feat2 in self._interactions:
            if feat1 in data.columns and feat2 in data.columns:
                interaction_name = f"{feat1}_x_{feat2}"
                data[interaction_name] = data[feat1] * data[feat2]

        return data


@dataclass
class StepBestLag:
    """
    Select optimal lags using Granger causality test.

    Tests multiple lag values to find those with significant Granger causality,
    then creates lag features for the selected lags.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable
    columns : selector, optional
        Which columns to create lags for. If None, uses all numeric columns except outcome
    max_lag : int, default=12
        Maximum lag to test
    test : str, default='ssr_ftest'
        Granger causality test: 'ssr_ftest', 'ssr_chi2test', 'lrtest', 'params_ftest'
    alpha : float, default=0.05
        Significance level for test
    add_const : bool, default=True
        Add constant to regression
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_best_lag
    >>>
    >>> # Find best lags up to 12
    >>> rec = recipe().step_best_lag(
    ...     outcome='target',
    ...     max_lag=12,
    ...     alpha=0.05
    ... )
    >>>
    >>> # Test specific predictors
    >>> rec = recipe().step_best_lag(
    ...     outcome='sales',
    ...     columns=['price', 'advertising'],
    ...     max_lag=6
    ... )

    Notes
    -----
    - Tests Granger causality for each lag up to max_lag
    - Keeps lags with p-value < alpha
    - Creates lag features: x_lag1, x_lag2, etc.
    - Requires stationary time series for valid results
    - Granger causality: X Granger-causes Y if past X helps predict Y
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    columns: Union[None, str, List[str], Callable] = None
    max_lag: int = 12
    test: str = "ssr_ftest"
    alpha: float = 0.05
    add_const: bool = True
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _best_lags: Dict[str, List[int]] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        """Validate parameters."""
        valid_tests = ["ssr_ftest", "ssr_chi2test", "lrtest", "params_ftest"]
        if self.test not in valid_tests:
            raise ValueError(f"test must be one of {valid_tests}, got {self.test}")

        if not (0 < self.alpha < 1):
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")

        if self.max_lag < 1:
            raise ValueError(f"max_lag must be >= 1, got {self.max_lag}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by finding optimal lags."""
        if self.skip or not training:
            return self

        from statsmodels.tsa.stattools import grangercausalitytests

        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        # Resolve columns
        if self.columns is None:
            value_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            value_cols = [self.columns]
        elif callable(self.columns):
            value_cols = resolve_selector(self.columns, data)
        else:
            value_cols = list(self.columns)

        # Remove outcome if accidentally included
        value_cols = [c for c in value_cols if c != self.outcome]

        if len(value_cols) == 0:
            raise ValueError("No columns for lag selection after resolving selector")

        best_lags = {}

        # Test each column
        for col in value_cols:
            # Prepare data for Granger test
            test_data = data[[self.outcome, col]].dropna()

            if len(test_data) < self.max_lag + 10:
                # Not enough data
                continue

            try:
                # Run Granger causality test
                result = grangercausalitytests(
                    test_data,
                    **_granger_call_kwargs(
                        grangercausalitytests,
                        maxlag=self.max_lag,
                        addconst=self.add_const,
                    ),
                )

                # Extract significant lags
                significant_lags = []
                for lag in range(1, self.max_lag + 1):
                    # Get p-value for this lag
                    p_value = result[lag][0][self.test][1]

                    if p_value < self.alpha:
                        significant_lags.append(lag)

                if len(significant_lags) > 0:
                    best_lags[col] = significant_lags

            except Exception as e:
                warnings.warn(f"Granger test failed for column '{col}': {e}")
                continue

        # Create prepared instance
        prepared = replace(self)
        prepared._selected_columns = value_cols
        prepared._best_lags = best_lags
        prepared._is_prepared = True

        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Create lag features for selected lags."""
        if not self._is_prepared:
            raise ValueError("Step must be prepped before baking")

        if self.skip:
            return data

        # Transform
        data = data.copy()

        # Create lag features
        for col, lags in self._best_lags.items():
            if col not in data.columns:
                continue

            for lag in lags:
                lag_name = f"{col}_lag{lag}"
                data[lag_name] = data[col].shift(lag)

        return data


# Export all step classes
__all__ = [
    "StepCleanAnomalies",
    "StepStationary",
    "StepDeseasonalize",
    "StepDetrend",
    "StepHStat",
    "StepBestLag",
]
