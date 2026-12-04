"""Conformal prediction for fitted parsnip models.

``ModelFit`` and ``NestedModelFit`` keep the public methods and delegate here.
MAPIE and the other conformal extras are imported inside the functions so a
missing optional dependency does not break ``import py_parsnip``.
"""

from typing import Any, Optional, Tuple, Union
import warnings

import numpy as np
import pandas as pd


def add_conformal_intervals_to_outputs(
    self, outputs: pd.DataFrame, conformal_alpha: Union[float, list], conformal_method: str
) -> pd.DataFrame:
    """
    Add conformal prediction intervals to outputs DataFrame.

    Internal method that computes conformal intervals for training data
    and merges them into the outputs DataFrame.

    Args:
        outputs: Outputs DataFrame from engine.extract_outputs()
        conformal_alpha: Confidence level(s) for conformal prediction
        conformal_method: Conformal prediction method

    Returns:
        Outputs DataFrame with conformal interval columns added
    """
    # Get training data from fit_data
    if "training_data" in self.fit_data:
        train_data = self.fit_data["training_data"]
    elif "original_training_data" in self.fit_data:
        train_data = self.fit_data["original_training_data"]
    else:
        warnings.warn(
            "Cannot add conformal intervals: training data not found in fit_data. "
            "Returning outputs without conformal columns.",
            UserWarning,
        )
        return outputs

    # Compute conformal predictions on training data
    try:
        conformal_preds = self.conformal_predict(
            train_data, alpha=conformal_alpha, method=conformal_method
        )
    except Exception as e:
        warnings.warn(
            f"Conformal prediction failed: {str(e)}. "
            "Returning outputs without conformal columns.",
            UserWarning,
        )
        return outputs

    # Merge conformal intervals into outputs DataFrame
    # Match by index position (both should have same order as training data)
    train_mask = outputs["split"] == "train"
    train_outputs = outputs[train_mask].copy()

    # Identify conformal interval columns (exclude .pred and .conf_method)
    conformal_cols = [
        col for col in conformal_preds.columns if col.startswith(".pred_") and col != ".pred"
    ]

    if len(train_outputs) == len(conformal_preds):
        # Align by position
        train_outputs = train_outputs.reset_index(drop=True)
        for col in conformal_cols:
            train_outputs[col] = conformal_preds[col].values

        # Merge back into full outputs
        outputs = outputs.copy()

        # Initialize conformal columns with np.nan (float dtype)
        # and assign values column-by-column to avoid broadcast issues
        # with multiple alpha values
        import numpy as np

        for col in conformal_cols:
            outputs[col] = np.nan  # Use np.nan for float dtype compatibility
            # Assign conformal values to training rows one column at a time
            # This avoids potential shape/broadcast issues with multi-column assignment
            outputs.loc[train_mask, col] = train_outputs[col].values

    return outputs


def model_fit_conformal_predict(
    self,
    new_data: pd.DataFrame,
    alpha: Union[float, list] = 0.05,
    method: str = "auto",
    calibration_data: Optional[pd.DataFrame] = None,
    _prepared_recipe: Optional[Any] = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Generate conformal prediction intervals.

    Conformal prediction provides distribution-free uncertainty quantification
    with finite-sample coverage guarantees. The intervals are valid under
    the exchangeability assumption (i.i.d. or specific time series methods).

    Parameters
    ----------
    new_data : DataFrame
        Test data for predictions
    alpha : float or list of float, default=0.05
        Significance level(s). 0.05 gives 95% prediction intervals.
        Can provide multiple values: [0.05, 0.1] for 95% and 90% intervals.
    method : str, default='auto'
        Conformal method to use:
        - 'auto': Automatically select based on model type and data size
        - 'split': Split conformal (O(1), best for large datasets)
        - 'cv+': Cross-validation+ (O(K), balanced approach)
        - 'jackknife+': Jackknife+ (O(n), data-efficient for small datasets)
        - 'enbpi': Ensemble Batch Prediction Intervals (block bootstrap for
          time-series-shaped data; requires an sklearn-compatible estimator,
          so it is *not* available for raw-path TS models — see Notes)
        - 'cqr': Conformalized Quantile Regression (for heteroscedastic data)
    calibration_data : DataFrame, optional
        Separate calibration dataset. If None, automatically splits from
        training data stored in fit_data.
    **kwargs : dict
        Additional arguments passed to MAPIE:
        - cv: Number of folds for CV+ (default: 5 for medium, 10 for large datasets)
        - n_resamplings: Number of bootstrap samples for EnbPI (default: 10)
        - n_jobs: Number of parallel jobs (default: -1, uses all CPUs)
        - random_state: Random seed for reproducibility

    Returns
    -------
    DataFrame
        Predictions with conformal intervals:
        - .pred: Point predictions
        - .pred_lower: Lower bound (single alpha) or .pred_lower_{coverage}
        - .pred_upper: Upper bound (single alpha) or .pred_upper_{coverage}
        - .conf_method: Method used
        - .conf_alpha: Significance level (single alpha only)
        - .conf_coverage: Target coverage = 1 - alpha (single alpha only)

    Examples
    --------
    Basic usage with automatic method selection:

    >>> from py_parsnip import linear_reg
    >>> spec = linear_reg()
    >>> fit = spec.fit(train_data, 'y ~ x1 + x2')
    >>> preds = fit.conformal_predict(test_data, alpha=0.05)
    >>> print(preds[['.pred', '.pred_lower', '.pred_upper']].head())

    Multiple confidence levels:

    >>> preds = fit.conformal_predict(test_data, alpha=[0.05, 0.1, 0.2])
    >>> # Returns 95%, 90%, and 80% intervals

    Time series with EnbPI:

    >>> from py_parsnip import prophet_reg
    >>> fit = prophet_reg().fit(ts_data, 'sales ~ date')
    >>> preds = fit.conformal_predict(
    ...     test_data,
    ...     method='enbpi',
    ...     n_resamplings=10
    ... )

    With explicit calibration set:

    >>> preds = fit.conformal_predict(
    ...     test_data,
    ...     calibration_data=calibration_set,
    ...     method='split'
    ... )

    Notes
    -----
    **Coverage Guarantees:**
    - Split, Jackknife-minmax: Exact 1-α coverage
    - CV+, Jackknife+: At least 1-2α coverage
    - EnbPI: Approximate 1-α for time series with distribution shifts

    **Method Selection Guidelines:**
    - Use 'split' for large datasets (n > 10k) or expensive models
    - Use 'cv+' for medium datasets (1k-10k)
    - Use 'jackknife+' for small datasets (< 1k)
    - Use 'enbpi' only for *standard-path* models that happen to be
      time-series-shaped (e.g. a tree/boosting model fit on lagged
      features). EnbPI's block bootstrap must refit the estimator on each
      resample, so it requires an sklearn-compatible ``fit``/``predict``
      interface. **Raw-path time series models** (prophet_reg, arima_reg,
      exp_smoothing, seasonal_reg, tbats_reg, theta_reg, croston_reg,
      stl_reg, varmax_reg, neural_prophet_reg, arima_boost, prophet_boost,
      recursive_reg) do *not* expose that interface — conformal_predict
      raises ``NotImplementedError`` for them. Use
      ``predict(type='conf_int')`` for their native intervals instead.
      ``method='auto'`` therefore never selects 'enbpi' for raw-path models.

    **Calibration Set Sizing:**
    - Aim for 1000+ samples when possible
    - Minimum 100 samples acceptable
    - Typically use 10-20% of training data

    References
    ----------
    - Vovk et al. (2005): Algorithmic Learning in a Random World
    - Barber et al. (2021): Predictive inference with the jackknife+
    - Xu & Xie (2021): Conformal Prediction Interval for Dynamic Time-Series
    - Romano et al. (2019): Conformalized Quantile Regression
    """
    from py_parsnip.utils.conformal_utils import (
        auto_select_method,
        validate_conformal_params,
        format_conformal_predictions,
        get_mapie_cv_config,
        is_time_series_model,
        split_calibration_data,
        split_calibration_time_series,
        detect_calibration_date_column,
        create_block_bootstrap,
        estimate_seasonal_period,
    )
    from mapie.regression import (
        SplitConformalRegressor,
        CrossConformalRegressor,
        TimeSeriesRegressor,
    )

    def _mapie_predict(wrapper, X, alpha_val, conformal_method):
        """Normalize prediction across mapie 1.2 class APIs."""
        if isinstance(wrapper, TimeSeriesRegressor):
            confidence_level = (
                1.0 - alpha_val
                if isinstance(alpha_val, (int, float))
                else [1.0 - a for a in alpha_val]
            )
            # EnbPI builds its interval around the *ensemble* prediction
            # (the bootstrap-aggregated estimate), not the single model
            # refit on the whole training set. MAPIE's predict() defaults
            # to ``ensemble=False``, which returns the whole-set prediction
            # — a DIFFERENT vector from the interval centre — so the
            # reported .pred can fall outside its own [.pred_lower,
            # .pred_upper] band (offset varies per-row, up to > half-width).
            # Passing ensemble=True returns the same aggregated prediction
            # the interval is anchored on, keeping .pred consistent with the
            # published bounds (lower <= pred <= upper). See conformal_utils
            # for the final ordering safeguard.
            return wrapper.predict(X, confidence_level=confidence_level, ensemble=True)
        else:
            # SplitConformalRegressor / CrossConformalRegressor
            return wrapper.predict_interval(X)

    # Guard: raw-path (time series) models cannot use conformal prediction
    # because they use a dict blueprint instead of a hardhat Blueprint,
    # and their engines raise NotImplementedError on fit() (only fit_raw).
    from py_parsnip.engine_registry import get_engine as _get_engine_for_guard

    _guard_engine = _get_engine_for_guard(self.spec.model_type, self.spec.engine)
    if hasattr(_guard_engine, "fit_raw"):
        raise NotImplementedError(
            f"Conformal prediction is not supported for time series models that use "
            f"the raw prediction path (model_type='{self.spec.model_type}'). "
            f"Use predict(type='conf_int') for native prediction intervals instead."
        )

    # Check if we already have a cached conformal wrapper.
    # Cache key includes: method, alpha, calibration_data identity (id),
    # and kwargs that affect fitting (calibration_size, random_state) so
    # that changing any of these does NOT return a stale cached result.
    _cal_id = id(calibration_data) if calibration_data is not None else None
    _cache_kwargs_key = (
        kwargs.get("calibration_size"),
        kwargs.get("random_state"),
    )
    if hasattr(self, "_conformal_wrapper") and self._conformal_wrapper is not None:
        if (
            hasattr(self, "_conformal_method")
            and self._conformal_method == method
            and hasattr(self, "_conformal_alpha")
            and self._conformal_alpha == alpha
            and getattr(self, "_conformal_cal_id", object()) == _cal_id
            and getattr(self, "_conformal_kwargs_key", object()) == _cache_kwargs_key
        ):
            mapie_wrapper = self._conformal_wrapper
            # Generate predictions with cached wrapper
            X_test = self._prepare_features_for_mapie(new_data)

            y_pred, y_pis = _mapie_predict(mapie_wrapper, X_test, alpha, method)

            return format_conformal_predictions(y_pred, y_pis, alpha, method)

    # Get training data from fit_data.
    #
    # C2 fix: prefer '_baked_training_data' (the recipe-processed DataFrame
    # stored by ModelSpec.fit()) over 'original_training_data' (the raw data).
    # This ensures that when calibration_data is None and we auto-split from
    # training data, the calibration set lives in the same feature space as
    # the trained model (i.e. recipe steps like normalize/lag have been applied).
    # For formula-only workflows '_baked_training_data' equals the original data,
    # so standard models are unaffected.
    if self.fit_data.get("_baked_training_data") is not None:
        train_data = self.fit_data["_baked_training_data"]
    elif "training_data" in self.fit_data:
        train_data = self.fit_data["training_data"]
    elif "original_training_data" in self.fit_data:
        train_data = self.fit_data["original_training_data"]
    else:
        raise ValueError(
            "Training data not found in fit_data. "
            "Conformal prediction requires access to training data. "
            "Engines must store either 'training_data' or 'original_training_data' in fit_data."
        )

    n_train = len(train_data)

    # Auto-select method if needed.
    #
    # R-01: only prefer EnbPI when the fitted estimator can actually be
    # refit by the block bootstrap. We reach this line only on the
    # standard (mold/forge) path — the raw-path guard above already raised
    # NotImplementedError for fit_raw engines — so a standard-path TS model
    # (e.g. a boosting forecaster on lagged features) genuinely exposes an
    # sklearn-compatible estimator and EnbPI is valid. Raw-path TS models
    # never reach here, so 'enbpi' is no longer auto-selected for them.
    is_ts = is_time_series_model(self.spec.model_type)
    if method == "auto":
        method = auto_select_method(
            self.spec.model_type,
            n_train,
            is_time_series=is_ts,
            supports_enbpi=True,  # standard path => sklearn-compatible estimator
        )

    # Validate parameters
    validate_conformal_params(alpha, method, n_train)

    # Handle calibration data
    if calibration_data is None:
        # Compute minimum calibration size for mapie 1.2+
        # mapie requires n_cal >= max(1/alpha, 1/(1-alpha)) for each alpha
        user_cal_size = kwargs.get("calibration_size", 0.15)
        if method == "split":
            alphas_list = [alpha] if isinstance(alpha, (int, float)) else alpha
            min_cal_samples = max(
                int(np.ceil(max(1.0 / a, 1.0 / (1.0 - a)))) + 1 for a in alphas_list
            )
            min_cal_fraction = min_cal_samples / n_train
            # Use the larger of user-specified and minimum required,
            # but cap at 0.5 to keep enough training data
            cal_size = min(max(user_cal_size, min_cal_fraction), 0.5)
        else:
            cal_size = user_cal_size

        # R-04: when a prepared recipe is available, split the *raw*
        # (unbaked) training data first, then re-prep the recipe on the
        # train subset only and bake the calibration set with it. Fitting
        # recipe statistics (normalize means/scales, PCA loadings, lag NaNs,
        # etc.) on the full training set before splitting would leak the
        # calibration rows into the preprocessing of the training rows,
        # breaking the calibration/test exchangeability that conformal
        # coverage relies on. The default (recipe baked on full data) is
        # only reached when no recipe object is available to re-prep.
        # Resolve the *unprepared* Recipe so we can re-fit it on the train
        # subset only. A PreparedRecipe exposes the original spec via
        # ``.recipe``; a bare Recipe is usable directly. Anything without a
        # ``prep`` entry point disables the leak-free path.
        reprep_recipe = None
        if _prepared_recipe is not None:
            if hasattr(_prepared_recipe, "recipe") and hasattr(_prepared_recipe.recipe, "prep"):
                reprep_recipe = _prepared_recipe.recipe
            elif hasattr(_prepared_recipe, "prep"):
                reprep_recipe = _prepared_recipe

        raw_for_split = None
        if reprep_recipe is not None:
            # Prefer the raw, unbaked data for the leak-free re-prep path.
            # NB: never use ``a or b`` on DataFrames (ambiguous truth value).
            raw_for_split = self.fit_data.get("original_training_data")
            if raw_for_split is None:
                raw_for_split = self.fit_data.get("training_data")
        if reprep_recipe is not None and raw_for_split is not None:
            split_source = raw_for_split
        else:
            # Either no recipe to re-prep (formula-only / standard model) or
            # no raw data available: split the (possibly baked) train_data.
            split_source = train_data
            reprep_recipe = None

        # R-03: use a TEMPORAL (chronological) calibration split whenever a
        # date column exists — the calibration fold must be the most recent
        # slice, not a random sample, or the i.i.d./exchangeability
        # assumption underpinning the coverage guarantee is violated. This
        # is no longer gated on is_time_series_model(): a plain regression
        # fit on dated data still needs a temporal split.
        date_col = detect_calibration_date_column(
            split_source, preferred=self.fit_data.get("date_col")
        )
        if date_col is not None:
            train_subset, cal_data = split_calibration_time_series(
                split_source, date_col, calibration_size=cal_size
            )
        else:
            # Use random split for genuinely cross-sectional (undated) data.
            formula = self.blueprint.formula if hasattr(self.blueprint, "formula") else None
            train_subset, cal_data = split_calibration_data(
                split_source,
                formula,  # type: ignore[arg-type]
                calibration_size=cal_size,
                random_state=kwargs.get("random_state", None),
            )

        if reprep_recipe is not None:
            # Re-prep on the training subset only, then bake both folds with
            # the leak-free recipe so calibration data never informs the
            # preprocessing fit applied to the training rows.
            fitted_subset_recipe = reprep_recipe.prep(train_subset)
            train_subset = fitted_subset_recipe.bake(train_subset)
            cal_data = fitted_subset_recipe.bake(cal_data)
    else:
        train_subset = train_data
        cal_data = calibration_data

    # Prepare data for MAPIE.
    # train_subset and cal_data are already in the correct feature space:
    # either raw (formula-only workflows) or baked (recipe workflows, handled above).
    # _prepare_data_for_mapie applies mold() on the data to extract X and y.
    X_train, y_train = self._prepare_data_for_mapie(train_subset)
    X_cal, y_cal = self._prepare_data_for_mapie(cal_data)
    X_test = self._prepare_features_for_mapie(new_data)

    # Get MAPIE configuration
    mapie_config = get_mapie_cv_config(method, len(train_subset), **kwargs)

    # Create MAPIE wrapper based on method
    estimator = self._create_sklearn_compatible_estimator()
    n_jobs = mapie_config.get("n_jobs", -1)

    if method == "enbpi":
        # Time series specific wrapper
        # Configure block bootstrap for temporal structure
        if "date_col" in self.fit_data:
            seasonal_period = estimate_seasonal_period(train_data, self.fit_data["date_col"])
        else:
            seasonal_period = kwargs.get("n_blocks", 10)

        cv = create_block_bootstrap(
            n_blocks=seasonal_period,
            n_resamplings=mapie_config.get("n_resamplings", 10),
            overlapping=False,
            random_state=kwargs.get("random_state", None),
        )

        mapie_wrapper = TimeSeriesRegressor(
            estimator=estimator, method="enbpi", cv=cv, agg_function="mean", n_jobs=n_jobs
        )

        # Fit on full training data (EnbPI uses internal CV)
        X_full = pd.concat([X_train, X_cal], axis=0)
        y_full = pd.concat([y_train, y_cal], axis=0)
        mapie_wrapper.fit(X_full, y_full)

    elif method == "split":
        # Split conformal: use separate calibration set
        confidence_level = (
            1.0 - alpha if isinstance(alpha, (int, float)) else [1.0 - a for a in alpha]
        )
        mapie_wrapper = SplitConformalRegressor(
            estimator=estimator, confidence_level=confidence_level, prefit=False, n_jobs=n_jobs
        )

        # Fit estimator on training subset, then conformalize on calibration data
        mapie_wrapper.fit(X_train, y_train)
        mapie_wrapper.conformalize(X_cal, y_cal)

    elif method == "cv+":
        # CV+ conformal: use cross-validation
        cv_folds = mapie_config.get("cv", 5)
        confidence_level = (
            1.0 - alpha if isinstance(alpha, (int, float)) else [1.0 - a for a in alpha]
        )

        mapie_wrapper = CrossConformalRegressor(
            estimator=estimator,
            confidence_level=confidence_level,
            method="plus",
            cv=cv_folds,
            n_jobs=n_jobs,
            random_state=kwargs.get("random_state", None),
        )

        # Fit and conformalize on full training data (CV handles calibration internally)
        X_full = pd.concat([X_train, X_cal], axis=0)
        y_full = pd.concat([y_train, y_cal], axis=0)
        mapie_wrapper.fit_conformalize(X_full, y_full)

    elif method == "jackknife+":
        # Jackknife+ conformal: leave-one-out CV
        confidence_level = (
            1.0 - alpha if isinstance(alpha, (int, float)) else [1.0 - a for a in alpha]
        )

        mapie_wrapper = CrossConformalRegressor(
            estimator=estimator,
            confidence_level=confidence_level,
            method="plus",
            cv=-1,  # -1 means leave-one-out
            n_jobs=n_jobs,
        )

        # Fit and conformalize on full training data
        X_full = pd.concat([X_train, X_cal], axis=0)
        y_full = pd.concat([y_train, y_cal], axis=0)
        mapie_wrapper.fit_conformalize(X_full, y_full)

    else:
        raise ValueError(
            f"Unknown conformal method: {method}. "
            f"Supported methods: 'split', 'cv+', 'jackknife+', 'enbpi', 'auto'"
        )

    # Generate predictions with intervals
    y_pred, y_pis = _mapie_predict(mapie_wrapper, X_test, alpha, method)

    # Cache wrapper for future predictions (key: method + alpha + cal identity + kwargs)
    self._conformal_wrapper = mapie_wrapper
    self._conformal_method = method
    self._conformal_alpha = alpha
    self._conformal_cal_id = _cal_id
    self._conformal_kwargs_key = _cache_kwargs_key

    # Format predictions
    result = format_conformal_predictions(y_pred, y_pis, alpha, method)

    # Add date column if available in new_data
    if "date" in new_data.columns:
        result.insert(0, "date", new_data["date"].values)
    elif "date_col" in self.fit_data and self.fit_data["date_col"] in new_data.columns:
        date_col = self.fit_data["date_col"]
        result.insert(0, "date", new_data[date_col].values)

    return result


def prepare_data_for_mapie(self, data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Prepare data for MAPIE (features and outcome).

    Parameters
    ----------
    data : DataFrame
        Data with both features and outcome

    Returns
    -------
    X : DataFrame
        Features
    y : Series
        Outcome variable
    """
    from py_hardhat import mold

    # Guard: raw-path models use a dict blueprint, not a Blueprint dataclass
    if isinstance(self.blueprint, dict):
        raise NotImplementedError(
            "Cannot prepare data for MAPIE: model uses a raw-path blueprint (dict). "
            "Conformal prediction is not supported for this model type. "
            "Use predict(type='conf_int') for native prediction intervals instead."
        )

    # Use mold() to get both predictors and outcomes
    # (forge() is for prediction only, no outcomes)
    molded = mold(self.blueprint.formula, data)

    # Extract features and outcome
    X = molded.predictors
    y = molded.outcomes.iloc[:, 0]  # type: ignore[union-attr]  # First outcome column

    # CRITICAL FIX: Remove "Intercept" column if present
    # patsy adds this column automatically, but sklearn handles intercept
    # via fit_intercept parameter. If we refit with "Intercept" as a feature,
    # sklearn treats it as a regular predictor, corrupting model.coef_
    # This matches the logic in sklearn_linear_reg.py:fit()
    if isinstance(X, pd.DataFrame) and "Intercept" in X.columns:
        X = X.drop(columns=["Intercept"])

    return X, y


def prepare_features_for_mapie(self, data: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare features for MAPIE prediction.

    Parameters
    ----------
    data : DataFrame
        New data with features

    Returns
    -------
    X : DataFrame
        Features
    """
    from py_hardhat import forge

    # Guard: raw-path models use a dict blueprint, not a Blueprint dataclass
    if isinstance(self.blueprint, dict):
        raise NotImplementedError(
            "Cannot prepare features for MAPIE: model uses a raw-path blueprint (dict). "
            "Conformal prediction is not supported for this model type. "
            "Use predict(type='conf_int') for native prediction intervals instead."
        )

    forged = forge(data, self.blueprint)
    X = forged.predictors

    # CRITICAL FIX: Remove "Intercept" column if present
    # Ensures consistency with _prepare_data_for_mapie()
    if isinstance(X, pd.DataFrame) and "Intercept" in X.columns:
        X = X.drop(columns=["Intercept"])

    return X


def create_sklearn_compatible_estimator(self) -> Any:
    """
    Create an sklearn-compatible estimator from the fitted model.

    This wraps the fitted engine model in an sklearn-compatible interface
    that MAPIE can use for refitting during calibration.

    Returns
    -------
    estimator
        sklearn-compatible estimator
    """
    from sklearn.base import BaseEstimator, RegressorMixin

    # Get the fitted engine model
    fitted_model = self.extract_fit_engine()

    # Check if model is already sklearn-compatible
    if hasattr(fitted_model, "fit") and hasattr(fitted_model, "predict"):
        return fitted_model

    # For non-sklearn models, create a wrapper
    class EngineWrapper(BaseEstimator, RegressorMixin):
        """Wrapper to make engine models sklearn-compatible."""

        def __init__(self, model_fit):
            self.model_fit = model_fit

        def fit(self, X, y):
            # Re-fit the model using the engine
            # This is needed for conformal calibration
            from py_parsnip.engine_registry import get_engine

            engine = get_engine(self.model_fit.spec.model_type, self.model_fit.spec.engine)

            # Create temporary blueprint and molded data
            from py_hardhat import mold

            temp_data = X.copy()
            temp_data["_outcome_"] = y

            molded = mold("_outcome_ ~ .", temp_data)

            # Fit engine
            fit_data = engine.fit(self.model_fit.spec, molded)
            self.fit_data_ = fit_data

            return self

        def predict(self, X):
            # Use engine's predict method
            from py_parsnip.engine_registry import get_engine

            engine = get_engine(self.model_fit.spec.model_type, self.model_fit.spec.engine)

            # Create temporary ModelFit for prediction
            from dataclasses import replace as dc_replace

            temp_fit = dc_replace(self.model_fit, fit_data=self.fit_data_)

            # Predict
            from py_hardhat import forge

            forged = forge(X, self.model_fit.blueprint)
            preds = engine.predict(temp_fit, forged, type="numeric")

            return preds[".pred"].values

    return EngineWrapper(self)


def nested_conformal_predict(
    self,
    new_data: pd.DataFrame,
    alpha: Union[float, list] = 0.05,
    method: str = "auto",
    calibration_data: Optional[pd.DataFrame] = None,
    per_group_calibration: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """
    Generate conformal prediction intervals for all groups.

    This method performs per-group conformal prediction by default, where each
    group gets its own calibration set and conformal intervals. This respects
    group-specific patterns and heterogeneity.

    Parameters
    ----------
    new_data : DataFrame
        Test data for predictions with group column
    alpha : float or list of float, default=0.05
        Significance level(s). 0.05 gives 95% prediction intervals.
    method : str, default='auto'
        Conformal method to use (see ModelFit.conformal_predict for options)
    calibration_data : DataFrame, optional
        Separate calibration dataset with group column. If None, automatically
        splits from training data stored in group_fits.
    per_group_calibration : bool, default=True
        If True, each group gets its own calibration set (respects heterogeneity).
        If False, pools calibration data across groups (stronger assumptions).
    **kwargs : dict
        Additional arguments passed to conformal prediction

    Returns
    -------
    DataFrame
        Predictions with conformal intervals and group column:
        - .pred: Point predictions
        - .pred_lower: Lower bound
        - .pred_upper: Upper bound
        - .conf_method: Method used
        - .conf_alpha: Significance level
        - group_col: Group identifier

    Examples
    --------
    Basic per-group conformal prediction:

    >>> spec = linear_reg()
    >>> nested_fit = spec.fit_nested(train_data, 'y ~ x1 + x2', group_col='store_id')
    >>> preds = nested_fit.conformal_predict(test_data, alpha=0.05)
    >>> # Each store gets its own intervals

    With pooled calibration across groups:

    >>> preds = nested_fit.conformal_predict(
    ...     test_data,
    ...     alpha=0.05,
    ...     per_group_calibration=False
    ... )

    Multiple confidence levels per group:

    >>> preds = nested_fit.conformal_predict(
    ...     test_data,
    ...     alpha=[0.05, 0.1, 0.2]
    ... )

    Notes
    -----
    **Per-Group vs Pooled Calibration:**
    - per_group_calibration=True (default): Each group has separate coverage.
      Use when groups have different uncertainty patterns.
    - per_group_calibration=False: All groups share calibration data.
      Use when groups are similar and you need more calibration samples.

    **Method Selection:**
    - Time series groups automatically use EnbPI
    - Auto-selection considers group-level sample sizes
    """
    if self.group_col not in new_data.columns:
        raise ValueError(f"Group column '{self.group_col}' not found in new_data")

    if per_group_calibration:
        # Per-group conformal prediction (default)
        all_predictions = []
        is_recursive = self.spec.model_type == "recursive_reg"

        for group, group_fit in self.group_fits.items():
            # Filter data for this group
            group_data = new_data[new_data[self.group_col] == group].copy()

            if len(group_data) == 0:
                continue  # Skip groups not in new_data

            # For recursive models, set date as index if needed
            if (
                is_recursive
                and "date" in group_data.columns
                and not isinstance(group_data.index, pd.DatetimeIndex)
            ):
                group_data = group_data.set_index("date")
                group_data_no_group = group_data.drop(columns=[self.group_col])
            else:
                # Remove group column before prediction
                group_data_no_group = group_data.drop(columns=[self.group_col])

            # Get group-specific calibration data if provided
            group_cal_data = None
            if calibration_data is not None:
                group_cal_data = calibration_data[calibration_data[self.group_col] == group].copy()
                if len(group_cal_data) > 0:
                    if is_recursive and "date" in group_cal_data.columns:
                        group_cal_data = group_cal_data.set_index("date")
                    group_cal_data = group_cal_data.drop(columns=[self.group_col])
                else:
                    group_cal_data = None

            # Get conformal predictions for this group
            try:
                group_preds = group_fit.conformal_predict(
                    group_data_no_group,
                    alpha=alpha,
                    method=method,
                    calibration_data=group_cal_data,
                    **kwargs,
                )

                # Add group column back
                group_preds[self.group_col] = group
                all_predictions.append(group_preds)

            except Exception as e:
                warnings.warn(
                    f"Conformal prediction failed for group {group}: {str(e)}. Skipping this group.",
                    UserWarning,
                )
                continue

        if len(all_predictions) == 0:
            raise ValueError(
                "No conformal predictions generated. Check that groups in new_data "
                "match groups in fitted model and that calibration data is sufficient."
            )

        # Combine predictions from all groups
        return pd.concat(all_predictions, ignore_index=True)

    else:
        # Pooled calibration across groups (less common)
        # This treats all groups as exchangeable for calibration
        raise NotImplementedError(
            "Pooled calibration (per_group_calibration=False) is not yet implemented. "
            "Use per_group_calibration=True for group-specific intervals."
        )
