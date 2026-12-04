"""
Utilities for conformal prediction intervals.

This module provides helper functions for:
- Auto-selecting conformal prediction methods
- Splitting calibration data
- Configuring MAPIE wrappers
- Formatting conformal prediction outputs
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Tuple, Dict, Any, TYPE_CHECKING
from sklearn.model_selection import train_test_split

if TYPE_CHECKING:
    from mapie.subsample import BlockBootstrap  # for string type annotations only


def is_time_series_model(model_type: str) -> bool:
    """
    Check if a model type is a time series model.

    Time series models require special handling (EnbPI, block bootstrap)
    to preserve temporal structure and handle non-exchangeable data.

    Parameters
    ----------
    model_type : str
        The model type identifier (e.g., 'prophet_reg', 'linear_reg')

    Returns
    -------
    bool
        True if model is time series, False otherwise
    """
    time_series_models = {
        "prophet_reg",
        "neural_prophet_reg",
        "arima_reg",
        "seasonal_reg",
        "exp_smoothing",
        "varmax_reg",
        "arima_boost",
        "prophet_boost",
        "recursive_reg",
        "tbats_reg",
        "theta_reg",
        "croston_reg",
        "stl_reg",
    }
    return model_type in time_series_models


def auto_select_method(
    model_type: str,
    n_samples: int,
    is_time_series: Optional[bool] = None,
    supports_enbpi: bool = False,
) -> str:
    """
    Automatically select the best conformal prediction method.

    Selection logic:
    1. Time series models that expose an sklearn-compatible estimator
       (``supports_enbpi=True``) → 'enbpi' (block-bootstrap intervals that
       respect temporal structure).
    2. Large datasets (>10k) → 'split' (O(1) complexity)
    3. Medium datasets (1k-10k) → 'cv+' (O(K) complexity, better intervals)
    4. Small datasets (<1k) → 'jackknife+' (O(n) complexity, data-efficient)

    .. note::
        EnbPI (Xu & Xie, 2021) is **not** auto-selected for raw-path time
        series models (prophet, ARIMA, exponential smoothing, etc.). Those
        engines only implement ``fit_raw``/``predict_raw`` and do not provide
        the sklearn-compatible ``fit``/``predict`` estimator that EnbPI's
        block bootstrap needs to refit on each resample — see the raw-path
        guard in ``ModelFit.conformal_predict``. For those models, native
        prediction intervals (``predict(type='conf_int')``) should be used
        instead. EnbPI remains reachable as an opt-in method (``method='enbpi'``)
        for standard-path estimators (e.g. a tree/boosting forecaster fit on
        lagged features) by setting ``supports_enbpi=True``.

    Parameters
    ----------
    model_type : str
        The model type identifier
    n_samples : int
        Number of training samples
    is_time_series : bool, optional
        Override automatic time series detection. Only used to *prefer* EnbPI
        when the estimator can actually support it (``supports_enbpi=True``).
    supports_enbpi : bool, default=False
        Whether the fitted estimator exposes an sklearn-compatible
        ``fit``/``predict`` interface that EnbPI's block bootstrap can refit.
        Raw-path time series engines do not, so the default is ``False`` and
        size-based selection is used for them.

    Returns
    -------
    str
        Recommended method: 'split', 'cv+', 'jackknife+', or 'enbpi'

    References
    ----------
    - Split conformal: Vovk et al. (2005)
    - CV+: Barber et al. (2021)
    - Jackknife+: Barber et al. (2021)
    - EnbPI: Xu & Xie (2021)
    """
    # Check if time series
    if is_time_series is None:
        is_time_series = is_time_series_model(model_type)

    # Only auto-select EnbPI when the estimator can actually be refit by the
    # block bootstrap. Raw-path TS models (supports_enbpi=False) fall through
    # to size-based selection — and are in any case blocked earlier by the
    # raw-path guard in conformal_predict, so auto-selecting 'enbpi' for them
    # would only produce a dead method string.
    if is_time_series and supports_enbpi:
        return "enbpi"

    # Select based on dataset size
    if n_samples > 10000:
        return "split"
    elif n_samples > 1000:
        return "cv+"
    else:
        return "jackknife+"


def split_calibration_data(
    data: pd.DataFrame,
    formula: str,
    calibration_size: float = 0.15,
    random_state: Optional[int] = None,
    stratify_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data into training and calibration sets.

    Reserves a portion of training data for calibration (computing
    nonconformity scores). The calibration set should be:
    - Independent from training (no data leakage)
    - Representative of test distribution
    - Large enough (aim for 1000+ samples, minimum 100)

    Parameters
    ----------
    data : DataFrame
        Full training dataset
    formula : str
        Model formula (e.g., 'y ~ x1 + x2')
    calibration_size : float, default=0.15
        Proportion to reserve for calibration (typically 0.1-0.2)
    random_state : int, optional
        Random seed for reproducibility
    stratify_col : str, optional
        Column name for stratified splitting (classification tasks)

    Returns
    -------
    train_data : DataFrame
        Data for model training
    calibration_data : DataFrame
        Data for conformal calibration

    Notes
    -----
    For time series data, use temporal splitting instead (most recent
    observations for calibration).
    """
    if calibration_size <= 0 or calibration_size >= 1:
        raise ValueError(f"calibration_size must be between 0 and 1, got {calibration_size}")

    # Determine stratification
    stratify = None
    if stratify_col and stratify_col in data.columns:
        stratify = data[stratify_col]

    # Split
    train_data, cal_data = train_test_split(
        data, test_size=calibration_size, random_state=random_state, stratify=stratify
    )

    return train_data, cal_data


def detect_calibration_date_column(
    data: pd.DataFrame,
    preferred: Optional[str] = None,
) -> Optional[str]:
    """
    Detect a date/time column to drive a temporal calibration split.

    Conformal calibration is only exchangeable within a temporally-ordered
    set when the calibration fold is the *most recent* slice of training data
    (not a random sample). This helper finds the column to order by.

    Detection order:
    1. ``preferred`` if it names an existing column.
    2. The sole datetime-typed column, if exactly one exists.
    3. A datetime-typed column literally named ``'date'``.

    Returns ``None`` when no unambiguous date column is found, in which case
    callers should fall back to a random calibration split.

    Parameters
    ----------
    data : DataFrame
        Candidate training data.
    preferred : str, optional
        A known date-column name (e.g. from ``fit_data['date_col']``).

    Returns
    -------
    str or None
        The name of the date column to order by, or ``None``.
    """
    if data is None or len(data) == 0:
        return None

    # 1. Explicit preference wins.
    if preferred is not None and preferred in data.columns:
        return preferred

    # 2. Single unambiguous datetime column.
    datetime_cols = [col for col in data.columns if pd.api.types.is_datetime64_any_dtype(data[col])]
    if len(datetime_cols) == 1:
        return datetime_cols[0]  # type: ignore[no-any-return]

    # 3. A datetime column conventionally named 'date'.
    if "date" in datetime_cols:
        return "date"

    return None


def split_calibration_time_series(
    data: pd.DataFrame, date_col: str, calibration_size: float = 0.15
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data preserving temporal ordering.

    Uses most recent observations for calibration (not random sampling).
    This preserves exchangeability within each set and avoids look-ahead bias.

    Parameters
    ----------
    data : DataFrame
        Time series dataset (should be sorted by date)
    date_col : str
        Name of date/time column
    calibration_size : float, default=0.15
        Proportion to reserve for calibration

    Returns
    -------
    train_data : DataFrame
        Earlier observations for training
    calibration_data : DataFrame
        Recent observations for calibration
    """
    if calibration_size <= 0 or calibration_size >= 1:
        raise ValueError(f"calibration_size must be between 0 and 1, got {calibration_size}")

    # Sort by date
    data = data.sort_values(date_col).reset_index(drop=True)

    # Split point
    n = len(data)
    split_idx = int(n * (1 - calibration_size))

    train_data = data.iloc[:split_idx]
    cal_data = data.iloc[split_idx:]

    return train_data, cal_data


def validate_conformal_params(
    alpha: Union[float, List[float]], method: str, n_samples: int
) -> None:
    """
    Validate conformal prediction parameters.

    Parameters
    ----------
    alpha : float or list of float
        Significance level(s), must be in (0, 1)
    method : str
        Conformal method identifier
    n_samples : int
        Number of samples in dataset

    Raises
    ------
    ValueError
        If parameters are invalid
    """
    # Validate alpha
    alphas = [alpha] if isinstance(alpha, (int, float)) else alpha
    for a in alphas:
        if not 0 < a < 1:
            raise ValueError(f"alpha must be between 0 and 1, got {a}")

    # Validate method
    valid_methods = {"auto", "split", "cv+", "jackknife+", "jackknife-minmax", "enbpi", "cqr"}
    if method not in valid_methods:
        raise ValueError(f"method must be one of {valid_methods}, got '{method}'")

    # Warn for small datasets with certain methods
    if method == "split" and n_samples < 300:
        import warnings

        warnings.warn(
            f"Split conformal with small dataset (n={n_samples}) may produce "
            f"wide intervals. Consider 'cv+' or 'jackknife+' for better coverage.",
            UserWarning,
        )

    # Warn for large datasets with Jackknife+
    if method == "jackknife+" and n_samples > 5000:
        import warnings

        warnings.warn(
            f"Jackknife+ requires O(n) model fits (n={n_samples}). "
            f"This may be slow. Consider 'split' or 'cv+' for efficiency.",
            UserWarning,
        )


def format_conformal_predictions(
    predictions: np.ndarray, intervals: np.ndarray, alpha: Union[float, List[float]], method: str
) -> pd.DataFrame:
    """
    Format conformal predictions into standardized DataFrame.

    Parameters
    ----------
    predictions : ndarray
        Point predictions, shape (n_samples,)
    intervals : ndarray
        Prediction intervals:
        - Single alpha: shape (n_samples, 2, 1) with [:, 0, 0] = lower, [:, 1, 0] = upper
        - Multiple alphas: shape (n_samples, 2, n_alpha)
    alpha : float or list of float
        Significance level(s)
    method : str
        Conformal method used

    Returns
    -------
    DataFrame
        Formatted predictions with columns:
        - .pred: point predictions
        - .pred_lower_{coverage}: lower bounds (if single alpha, no suffix)
        - .pred_upper_{coverage}: upper bounds (if single alpha, no suffix)
        - .conf_method: method identifier
        - .conf_alpha: significance level (if single alpha)
    """
    alphas = [alpha] if isinstance(alpha, (int, float)) else alpha
    n_alphas = len(alphas)

    # Base DataFrame
    result = pd.DataFrame({".pred": predictions, ".conf_method": method})

    # Add interval columns
    if n_alphas == 1:
        # Single alpha: simple column names
        result[".pred_lower"] = intervals[:, 0, 0]
        result[".pred_upper"] = intervals[:, 1, 0]
        result[".conf_alpha"] = alphas[0]
        result[".conf_coverage"] = 1 - alphas[0]
    else:
        # Multiple alphas: suffixed column names
        for i, a in enumerate(alphas):
            coverage = int((1 - a) * 100)
            result[f".pred_lower_{coverage}"] = intervals[:, 0, i]
            result[f".pred_upper_{coverage}"] = intervals[:, 1, i]

    return result


def get_mapie_cv_config(method: str, n_samples: int, **kwargs) -> Dict[str, Any]:
    """
    Get cross-validation configuration for MAPIE.

    Parameters
    ----------
    method : str
        Conformal method ('split', 'cv+', 'jackknife+', etc.)
    n_samples : int
        Number of training samples
    **kwargs : dict
        Override defaults (cv, n_resamplings, etc.)

    Returns
    -------
    dict
        Configuration dict for MAPIE
    """
    config = {}

    if method == "split":
        config["method"] = "base"
        config["cv"] = "split"

    elif method == "cv+":
        config["method"] = "plus"
        # Default to 5 folds for medium datasets, 10 for larger
        default_cv = 10 if n_samples > 5000 else 5
        config["cv"] = kwargs.get("cv", default_cv)

    elif method == "jackknife+":
        config["method"] = "plus"
        config["cv"] = -1  # type: ignore[assignment]  # Leave-one-out

    elif method == "jackknife-minmax":
        config["method"] = "minmax"
        config["cv"] = -1  # type: ignore[assignment]

    elif method == "enbpi":
        config["method"] = "enbpi"
        config["n_resamplings"] = kwargs.get("n_resamplings", 10)
        # BlockBootstrap configuration handled separately

    elif method == "cqr":
        config["method"] = "cqr"
        config["cv"] = kwargs.get("cv", "split")

    # Add parallelization if available
    config["n_jobs"] = kwargs.get("n_jobs", -1)

    return config


def estimate_seasonal_period(data: pd.DataFrame, date_col: str) -> int:
    """
    Estimate seasonal period from time series data.

    Parameters
    ----------
    data : DataFrame
        Time series data
    date_col : str
        Date column name

    Returns
    -------
    int
        Estimated period (e.g., 7 for daily with weekly seasonality,
        12 for monthly with annual seasonality), or 10 as default
    """
    if date_col not in data.columns:
        return 10  # Default fallback

    dates = pd.to_datetime(data[date_col])
    if len(dates) < 2:
        return 10  # Default fallback

    # Infer frequency
    try:
        freq = pd.infer_freq(dates)
    except (ValueError, TypeError):
        return 10  # Default fallback

    if freq is None:
        return 10  # Default fallback

    # Map frequency to seasonal periods
    # Handle both old and new pandas frequency codes
    freq_map = {
        "D": 7,  # Daily → weekly seasonality
        "W": 52,  # Weekly → annual seasonality
        "MS": 12,  # Month start → annual seasonality
        "M": 12,  # Month end → annual seasonality
        "ME": 12,  # Month end (new pandas) → annual seasonality
        "Q": 4,  # Quarter → annual seasonality
        "QE": 4,  # Quarter end (new pandas) → annual seasonality
        "H": 24,  # Hourly → daily seasonality (deprecated)
        "h": 24,  # Hourly → daily seasonality (new pandas)
        "T": 60,  # Minute → hourly seasonality (deprecated)
        "min": 60,  # Minute → hourly seasonality (new pandas)
        "S": 60,  # Second → minute seasonality
        "Y": 1,  # Yearly → no sub-annual seasonality
        "YE": 1,  # Year end (new pandas) → no sub-annual seasonality
    }

    # Extract base frequency code (first character or full code)
    # Handle multi-character codes like 'MS', 'QE', etc.
    for code in ["MS", "ME", "QE", "min", "YE"]:
        if freq.startswith(code):
            return freq_map.get(code, 10)

    # Single character codes
    return freq_map.get(freq[0] if freq else None, 10)  # type: ignore[arg-type]  # Default to 10


def create_block_bootstrap(
    n_blocks: Optional[int] = None,
    n_resamplings: int = 10,
    overlapping: bool = False,
    random_state: Optional[int] = None,
) -> "BlockBootstrap":
    """
    Create block bootstrap configuration for time series.

    Block bootstrap preserves temporal structure by resampling blocks
    of consecutive observations rather than individual points.

    Parameters
    ----------
    n_blocks : int, optional
        Number of blocks (default: 10, or seasonal period if detected)
    n_resamplings : int, default=10
        Number of bootstrap samples
    overlapping : bool, default=False
        Whether blocks can overlap (False avoids data leakage)
    random_state : int, optional
        Random seed

    Returns
    -------
    BlockBootstrap
        Configured bootstrap sampler
    """
    from mapie.subsample import BlockBootstrap

    return BlockBootstrap(
        n_resamplings=n_resamplings,
        n_blocks=n_blocks or 10,
        overlapping=overlapping,
        random_state=random_state,
    )


def add_conformal_intervals(
    outputs_df: pd.DataFrame,
    conformal_preds: pd.DataFrame,
    on: Union[str, List[str], None] = None,
    how: str = "left",
) -> pd.DataFrame:
    """
    Merge conformal prediction intervals into outputs DataFrame from extract_outputs().

    Preserves all metadata (model, model_group_name, group, date, split, actuals, fitted, etc.)
    while adding conformal interval columns (.pred_lower, .pred_upper, .conf_method).

    Parameters
    ----------
    outputs_df : DataFrame
        DataFrame from extract_outputs() with all metadata
    conformal_preds : DataFrame
        DataFrame from conformal_predict() with intervals
    on : str or list of str, optional
        Column(s) to merge on. If None, uses index alignment.
        Common options: 'date', ['date', 'group'], etc.
    how : str, default='left'
        Merge strategy ('left', 'inner', 'outer'). Default 'left' preserves all outputs rows.

    Returns
    -------
    DataFrame
        DataFrame with original outputs columns PLUS conformal interval columns

    Examples
    --------
    >>> # Basic usage - align by index
    >>> outputs, coefs, stats = fit.extract_outputs()
    >>> conformal_preds = fit.conformal_predict(data, alpha=0.05)
    >>> combined = add_conformal_intervals(outputs, conformal_preds)

    >>> # Align by date for time series
    >>> combined = add_conformal_intervals(
    ...     outputs, conformal_preds, on='date'
    ... )

    >>> # Align by date + group for nested models
    >>> combined = add_conformal_intervals(
    ...     outputs, conformal_preds, on=['date', 'group']
    ... )

    Notes
    -----
    - Identifies conformal columns as those starting with .pred_lower, .pred_upper, or .conf_
    - Handles both single alpha (.pred_lower, .pred_upper) and multiple alphas (.pred_lower_95, etc.)
    - Missing matches filled with pd.NA
    - Validates presence of required conformal columns
    """
    # Validate inputs
    if outputs_df.empty:
        raise ValueError("outputs_df cannot be empty")
    if conformal_preds.empty:
        raise ValueError("conformal_preds cannot be empty")

    # Check for required conformal columns
    has_single_alpha = (
        ".pred_lower" in conformal_preds.columns and ".pred_upper" in conformal_preds.columns
    )

    # Check for multiple alpha columns
    multi_alpha_cols = [
        col
        for col in conformal_preds.columns
        if col.startswith(".pred_lower_") or col.startswith(".pred_upper_")
    ]

    has_multi_alpha = len(multi_alpha_cols) > 0

    if not has_single_alpha and not has_multi_alpha:
        raise ValueError(
            "conformal_preds must have .pred_lower and .pred_upper columns "
            "(or .pred_lower_XX and .pred_upper_XX for multiple alphas)"
        )

    # Identify conformal columns to merge
    conformal_cols = []

    # Single alpha columns
    if has_single_alpha:
        conformal_cols.extend([".pred_lower", ".pred_upper"])

    # Multiple alpha columns
    conformal_cols.extend(multi_alpha_cols)

    # Add metadata columns (.conf_method, .conf_alpha, .conf_coverage)
    for col in [".conf_method", ".conf_alpha", ".conf_coverage"]:
        if col in conformal_preds.columns:
            conformal_cols.append(col)

    # Add .pred if not already in outputs_df
    if ".pred" in conformal_preds.columns and ".pred" not in outputs_df.columns:
        conformal_cols.append(".pred")

    # Validate merge column(s)
    if on is not None:
        merge_cols = [on] if isinstance(on, str) else on

        # Check outputs_df
        missing_in_outputs = [col for col in merge_cols if col not in outputs_df.columns]
        if missing_in_outputs:
            raise ValueError(
                f"Merge columns {missing_in_outputs} not found in outputs_df. "
                f"Available columns: {list(outputs_df.columns)}"
            )

        # Check conformal_preds
        missing_in_conformal = [col for col in merge_cols if col not in conformal_preds.columns]
        if missing_in_conformal:
            raise ValueError(
                f"Merge columns {missing_in_conformal} not found in conformal_preds. "
                f"Available columns: {list(conformal_preds.columns)}"
            )

    # Perform merge
    if on is None:
        # Index-based merge
        # Reset index to ensure proper alignment
        outputs_with_idx = outputs_df.reset_index(drop=False)
        conformal_with_idx = conformal_preds[conformal_cols].reset_index(drop=False)

        # Merge on index column
        if "index" in outputs_with_idx.columns and "index" in conformal_with_idx.columns:
            merged = pd.merge(
                outputs_with_idx,
                conformal_with_idx,
                on="index",
                how=how,
                suffixes=("", "_conformal"),
            )
            # Drop the index column
            merged = merged.drop(columns="index")
        else:
            # Use positional merge
            for col in conformal_cols:
                if col in conformal_preds.columns:
                    if len(outputs_df) == len(conformal_preds):
                        outputs_df[col] = conformal_preds[col].values
                    else:
                        # Length mismatch - fill with NA
                        outputs_df[col] = pd.NA
            merged = outputs_df
    else:
        # Column-based merge
        merged = pd.merge(
            outputs_df,
            conformal_preds[conformal_cols + ([on] if isinstance(on, str) else on)],
            on=on,
            how=how,
            suffixes=("", "_conformal"),
        )

    # Handle duplicate columns from suffixes
    duplicate_cols = [col for col in merged.columns if col.endswith("_conformal")]
    if duplicate_cols:
        # Drop the conformal suffixed duplicates (keep original)
        merged = merged.drop(columns=duplicate_cols)

    return merged
