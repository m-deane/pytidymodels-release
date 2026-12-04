"""
Steps for imputing missing values

Provides mean, median, mode, KNN, and linear interpolation imputation.
"""

from dataclasses import dataclass
from typing import List, Optional, Dict, Any, Union, Callable
import pandas as pd
import numpy as np

from py_recipes.selectors import resolve_selector, resolve_step_columns


def _resolve_impute_columns(
    user_columns,
    data: pd.DataFrame,
    include_non_numeric: bool = False,
    require_train_nan: bool = False,
) -> List[str]:
    """Resolve an impute step's target columns under the default-selector policy.

    Explicit user selections (names, lists, selectors) are honored as-is —
    including explicitly naming the outcome or passing ``all_numeric()``.

    Omitted columns (``None``) default to numeric PREDICTORS — the outcome is
    excluded, with the univariate ``all_numeric()`` fallback provided by
    :func:`py_recipes.selectors.resolve_step_columns`. Steps that also impute
    categoricals (mode, bag) additionally receive the non-numeric, non-outcome
    columns.

    This mirrors ``impute_mice.py`` and fixes R-2 (ultra review 2026-06-10):
    the previous ``where(numeric & isna.any())`` default imputed the OUTCOME,
    so fabricated targets were silently scored as real observations on test
    folds.

    ``require_train_nan`` intentionally defaults to ``False``: for every
    per-column-statistic/model imputer (mean, median, mode, KNN, linear,
    roll, LOCF) the default candidate set is every selector-matched column,
    *not* just ones that happen to already have a NaN in the training frame.
    Filtering by training-time ``isna().any()`` (the pre-fix behaviour) meant
    a column that was fully populated at ``prep()`` time never got a fill
    statistic computed for it at all, so a NaN that only appears later — in
    predict/forecast/serving data, e.g. an external regressor with gaps only
    near the forecast horizon — silently passed straight through ``bake()``
    untouched. Each of those steps' ``bake()`` only ever *touches* cells that
    are actually NaN in the frame being baked (``fillna``/interpolate/masked
    write), so widening the candidate set has no effect on already-populated
    columns; it only ensures a fill value/model exists in case one is needed
    later. ``StepImputeBag`` passes ``require_train_nan=True`` and keeps the
    narrower, NaN-filtered set: unlike the others it fits a *supervised*
    model per target column using every OTHER non-target column as a
    predictor (``impute_with_cols``), so widening its target set would eat
    into its own predictor pool and could turn an otherwise-fittable case
    into "no predictor columns left" (see
    ``test_bag_raises_when_no_imputation_predictors_remain`` /
    ``test_bag_outcome_nan_preserved`` in
    ``tests/test_recipes/test_impute_outcome_default_r2.py``).

    Args:
        user_columns: The step's ``columns`` argument (None = policy default)
        data: Training data (may carry ``_recipe_outcome`` context)
        include_non_numeric: Also include non-numeric (e.g. categorical)
            non-outcome columns in the default selection
        require_train_nan: Restrict the default candidate set to columns that
            already have >=1 NaN in the TRAINING frame (StepImputeBag only —
            see rationale above)

    Returns:
        List of column names to impute
    """
    if user_columns is not None:
        return resolve_selector(user_columns, data)

    cols = resolve_step_columns(None, data)
    if require_train_nan:
        cols = [c for c in cols if data[c].isna().any()]

    if include_non_numeric:
        outcome = getattr(data, "_recipe_outcome", None)
        extra = [
            c
            for c in data.columns
            if c not in cols and c != outcome and not pd.api.types.is_numeric_dtype(data[c])
        ]
        if require_train_nan:
            extra = [c for c in extra if data[c].isna().any()]
        cols = cols + extra
    return cols


_ROLL_STATISTICS = {
    "mean": np.nanmean,
    "median": np.nanmedian,
    "max": np.nanmax,
    "min": np.nanmin,
}


def _resolve_roll_statistic(statistic):
    """Resolve a rolling-impute ``statistic`` argument to a callable.

    Accepts ``None`` (-> ``np.nanmedian``, the default), a string shortcut
    (``'mean'`` | ``'median'`` | ``'max'`` | ``'min'``, all NaN-aware), or any
    user-supplied callable (honored verbatim). Unknown strings raise
    ``ValueError`` listing the allowed values.
    """
    if statistic is None:
        return np.nanmedian
    if isinstance(statistic, str):
        try:
            return _ROLL_STATISTICS[statistic]
        except KeyError:
            raise ValueError(
                f"statistic must be one of {sorted(_ROLL_STATISTICS)} or a "
                f"callable; got {statistic!r}"
            )
    return statistic


@dataclass
class StepImputeMean:
    """
    Impute missing values using mean.

    Replaces NA values in numeric columns with the training mean.

    Attributes:
        columns: Columns to impute (None = all numeric with NA, or use selector)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeMean":
        """
        Calculate means for training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeMean with mean values
        """
        # Determine columns to impute (default: numeric predictors with NaN,
        # outcome excluded — R-2 fix)
        cols = _resolve_impute_columns(self.columns, data)

        # Calculate means
        means = {}
        for col in cols:
            if col in data.columns:
                means[col] = data[col].mean()

        return PreparedStepImputeMean(means=means)


@dataclass
class PreparedStepImputeMean:
    """
    Fitted mean imputation step.

    Attributes:
        means: Dictionary mapping column names to mean values
    """

    means: Dict[str, float]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values with means.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        result = data.copy()

        for col, mean_val in self.means.items():
            if col in result.columns:
                result[col] = result[col].fillna(mean_val)

        return result


@dataclass
class StepImputeMedian:
    """
    Impute missing values using median.

    Replaces NA values in numeric columns with the training median.

    Attributes:
        columns: Columns to impute (None = all numeric with NA, or use selector)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeMedian":
        """
        Calculate medians for training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeMedian with median values
        """
        # Determine columns to impute (default: numeric predictors with NaN,
        # outcome excluded — R-2 fix)
        cols = _resolve_impute_columns(self.columns, data)

        # Calculate medians
        medians = {}
        for col in cols:
            if col in data.columns:
                medians[col] = data[col].median()

        return PreparedStepImputeMedian(medians=medians)


@dataclass
class PreparedStepImputeMedian:
    """
    Fitted median imputation step.

    Attributes:
        medians: Dictionary mapping column names to median values
    """

    medians: Dict[str, float]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values with medians.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        result = data.copy()

        for col, median_val in self.medians.items():
            if col in result.columns:
                result[col] = result[col].fillna(median_val)

        return result


@dataclass
class StepImputeMode:
    """
    Impute missing values using mode (most frequent value).

    Replaces NA values with the most common value.
    Works for both numeric and categorical columns.

    Attributes:
        columns: Columns to impute (None = all columns with NA, or use selector)
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeMode":
        """
        Calculate mode for training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeMode with mode values
        """
        # Determine columns to impute (default: numeric predictor + categorical
        # columns with NaN, outcome excluded — R-2 fix)
        cols = _resolve_impute_columns(self.columns, data, include_non_numeric=True)

        # Calculate modes
        modes = {}
        for col in cols:
            if col in data.columns:
                mode_series = data[col].mode()
                if len(mode_series) > 0:
                    modes[col] = mode_series.iloc[0]
                else:
                    modes[col] = None

        return PreparedStepImputeMode(modes=modes)


@dataclass
class PreparedStepImputeMode:
    """
    Fitted mode imputation step.

    Attributes:
        modes: Dictionary mapping column names to mode values
    """

    modes: Dict[str, Any]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values with modes.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        result = data.copy()

        for col, mode_val in self.modes.items():
            if col in result.columns and mode_val is not None:
                result[col] = result[col].fillna(mode_val)

        return result


@dataclass
class StepImputeKnn:
    """
    Impute missing values using K-Nearest Neighbors.

    Uses KNN algorithm to impute missing values based on similar observations.
    Useful when missing values have patterns related to other features.

    Attributes:
        columns: Columns to impute (None = all numeric with NA, or use selector)
        neighbors: Number of neighbors to use (default: 5)
        weights: Weight function ('uniform' or 'distance')
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    neighbors: int = 5
    weights: str = "uniform"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeKnn":
        """
        Fit KNN imputer on training data.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeKnn with fitted imputer
        """
        from sklearn.impute import KNNImputer

        # Determine columns to impute (default: numeric predictors with NaN,
        # outcome excluded — R-2 fix)
        cols = _resolve_impute_columns(self.columns, data)

        if len(cols) == 0:
            return PreparedStepImputeKnn(columns=[], imputer=None, feature_names=[])

        # Get all numeric columns for context. The outcome is excluded from
        # the context features unless the user explicitly asked to impute it —
        # otherwise test-time outcome values would influence predictor
        # imputation (outcome leak), and prediction data without the outcome
        # column could not be baked.
        all_numeric = data.select_dtypes(include=[np.number]).columns.tolist()
        outcome = getattr(data, "_recipe_outcome", None)
        if outcome is not None and outcome not in cols:
            all_numeric = [c for c in all_numeric if c != outcome]

        # Fit imputer on numeric data
        imputer = KNNImputer(n_neighbors=self.neighbors, weights=self.weights)
        imputer.fit(data[all_numeric])

        return PreparedStepImputeKnn(columns=cols, imputer=imputer, feature_names=all_numeric)


@dataclass
class PreparedStepImputeKnn:
    """
    Fitted KNN imputation step.

    Attributes:
        columns: Columns to impute
        imputer: Fitted KNNImputer
        feature_names: All numeric feature names used for imputation
    """

    columns: List[str]
    imputer: Any
    feature_names: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using KNN.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        if self.imputer is None or len(self.columns) == 0:
            return data.copy()

        result = data.copy()

        # Transform numeric features
        numeric_data = result[self.feature_names]
        imputed_data = self.imputer.transform(numeric_data)
        imputed_df = pd.DataFrame(imputed_data, columns=self.feature_names, index=result.index)

        # Update only the genuinely-missing cells of the TARGET columns
        # (masked write). Two reasons this must be masked, not a whole-column
        # overwrite:
        #  1. R-2 fix: writing back all feature_names overwrote context
        #     columns — including the outcome — that the user never asked to
        #     impute.
        #  2. self.columns now includes columns that had NO NaN in the
        #     training frame (they are still legitimate default-selector
        #     targets — see _resolve_impute_columns). A blanket
        #     `result[col] = imputed_df[col]` would silently upcast an
        #     already-clean int column to the imputer's float64 output even
        #     when there is nothing to fill. Masking to `isna()` leaves such
        #     columns byte-for-byte untouched while still filling a NaN that
        #     only appears at bake/predict time.
        for col in self.columns:
            if col in result.columns and col in imputed_df.columns:
                missing = result[col].isna()
                if missing.any():
                    result.loc[missing, col] = imputed_df.loc[missing, col]

        return result


@dataclass
class StepImputeLinear:
    """
    Impute missing values using linear interpolation.

    Fills missing values by linear interpolation between adjacent values.
    Particularly useful for time series data.

    Attributes:
        columns: Columns to impute (None = all numeric with NA, or use selector)
        limit: Maximum number of consecutive NAs to fill (None = no limit)
        limit_direction: Direction to fill ('forward', 'backward', or 'both')
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    limit: Optional[int] = None
    limit_direction: str = "both"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeLinear":
        """
        Prepare linear interpolation step.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeLinear ready to interpolate
        """
        # Determine columns to impute (default: numeric predictors with NaN,
        # outcome excluded — R-2 fix)
        cols = _resolve_impute_columns(self.columns, data)

        return PreparedStepImputeLinear(
            columns=cols, limit=self.limit, limit_direction=self.limit_direction
        )


@dataclass
class PreparedStepImputeLinear:
    """
    Fitted linear interpolation step.

    Attributes:
        columns: Columns to impute
        limit: Maximum consecutive NAs to fill
        limit_direction: Direction to fill
    """

    columns: List[str]
    limit: Optional[int]
    limit_direction: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using linear interpolation.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        result = data.copy()

        for col in self.columns:
            if col in result.columns:
                result[col] = result[col].interpolate(
                    method="linear", limit=self.limit, limit_direction=self.limit_direction
                )

        return result


@dataclass
class StepImputeBag:
    """
    Impute missing values using bagged tree models.

    Creates bagged tree models to impute missing data. For each variable
    requiring imputation, a bagged tree is created where the variable is
    the outcome and other variables are predictors.

    Attributes:
        columns: Columns to impute (None = all columns with NA, or use selector)
        impute_with: Columns to use as predictors (None = all other columns)
        trees: Number of bagged trees to use (default: 25)
        seed_val: Random seed for reproducibility
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    impute_with: Optional[List[str]] = None
    trees: int = 25
    seed_val: int = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeBag":
        """
        Fit bagged tree models for imputation.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeBag with fitted models
        """
        from sklearn.ensemble import BaggingRegressor, BaggingClassifier
        from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

        # Set seed if provided
        random_state = self.seed_val if self.seed_val is not None else None

        # Determine columns to impute (default: numeric predictor + categorical
        # columns with NaN, outcome excluded — R-2 fix). require_train_nan=True:
        # unlike the other impute steps, Bag fits a supervised model per target
        # column using every OTHER non-target column as a predictor, so widening
        # the target set to spotless columns would shrink its own predictor pool
        # (see _resolve_impute_columns docstring).
        cols = _resolve_impute_columns(
            self.columns, data, include_non_numeric=True, require_train_nan=True
        )

        if len(cols) == 0:
            return PreparedStepImputeBag(
                columns=[], models={}, impute_with_cols=[], feature_types={}
            )

        # Determine predictor columns
        if self.impute_with is None:
            # Use all other columns except those being imputed. The outcome is
            # also excluded (unless it is itself being imputed explicitly) so
            # that (a) test-time outcome values cannot influence predictor
            # imputation and (b) prediction data without the outcome column
            # can still be baked (R-2 fix).
            outcome = getattr(data, "_recipe_outcome", None)
            impute_with_cols = [col for col in data.columns if col not in cols and col != outcome]
        else:
            # Remove columns being imputed from impute_with list
            impute_with_cols = [col for col in self.impute_with if col not in cols]

        if len(impute_with_cols) == 0:
            raise ValueError(
                f"step_impute_bag has no predictor columns left to impute "
                f"with: every available column is itself being imputed "
                f"({cols}) and the outcome is excluded by default. "
                f"Pass impute_with=[...] explicitly (e.g. the outcome column, "
                f"accepting the leak), narrow columns=, or use a univariate "
                f"impute step (step_impute_mean/median/roll) instead. "
                f"Previously this crashed inside sklearn with an opaque "
                f"'at least one array or dtype is required' error."
            )

        # Fit models for each column
        models = {}
        feature_types = {}

        for col in cols:
            # Determine if target is numeric or categorical
            is_numeric = pd.api.types.is_numeric_dtype(data[col])
            is_integer = pd.api.types.is_integer_dtype(data[col])
            feature_types[col] = {
                "is_numeric": is_numeric,
                "is_integer": is_integer,
                "dtype": data[col].dtype,
            }

            # Get rows without missing values in target
            not_missing = ~data[col].isna()

            if not_missing.sum() == 0:
                # No training data available
                models[col] = None
                continue

            # Prepare training data
            y_train = data.loc[not_missing, col]
            X_train = data.loc[not_missing, impute_with_cols]

            # Create and fit bagged model
            if is_numeric:
                # Regression for numeric
                base_estimator = DecisionTreeRegressor(max_depth=None)
                model = BaggingRegressor(
                    estimator=base_estimator,
                    n_estimators=self.trees,
                    random_state=random_state,
                    n_jobs=-1,
                )
            else:
                # Classification for categorical
                base_estimator = DecisionTreeClassifier(max_depth=None)
                model = BaggingClassifier(
                    estimator=base_estimator,
                    n_estimators=self.trees,
                    random_state=random_state,
                    n_jobs=-1,
                )

            # Fit model (handles missing values in predictors via tree-based models)
            model.fit(X_train, y_train)
            models[col] = model

        return PreparedStepImputeBag(
            columns=cols,
            models=models,
            impute_with_cols=impute_with_cols,
            feature_types=feature_types,
        )


@dataclass
class PreparedStepImputeBag:
    """
    Fitted bagged tree imputation step.

    Attributes:
        columns: Columns to impute
        models: Dictionary of fitted bagged tree models
        impute_with_cols: Predictor columns used for imputation
        feature_types: Dictionary of feature type information
    """

    columns: List[str]
    models: Dict[str, Any]
    impute_with_cols: List[str]
    feature_types: Dict[str, Dict[str, Any]]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using bagged tree models.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        result = data.copy()

        for col in self.columns:
            if col not in result.columns:
                continue

            model = self.models.get(col)
            if model is None:
                continue

            # Find rows with missing values
            missing = result[col].isna()

            if not missing.any():
                continue

            # Prepare predictor data
            X_pred = result.loc[missing, self.impute_with_cols]

            # Make predictions
            predictions = model.predict(X_pred)

            # Convert back to original type if needed
            feature_info = self.feature_types[col]
            if feature_info["is_integer"]:
                predictions = np.round(predictions).astype(feature_info["dtype"])
            elif not feature_info["is_numeric"]:
                # For categorical, ensure same dtype
                predictions = predictions.astype(feature_info["dtype"])

            # Impute missing values
            result.loc[missing, col] = predictions

        return result


@dataclass
class StepImputeRoll:
    """
    Impute numeric data using a rolling window statistic.

    Substitutes missing values of numeric variables by a measure of location
    (e.g. median) within a moving window. Particularly useful for time series data.

    Attributes:
        columns: Columns to impute (None = all numeric with NA, or use selector)
        window: Size of rolling window (must be odd integer >= 3, default: 5)
        statistic: How to compute the imputed value within the window. One of
            the NaN-aware string shortcuts ``'mean'`` | ``'median'`` | ``'max'``
            | ``'min'``, any callable taking a 1-D array, or ``None`` for the
            default (``np.nanmedian``).
        center: If ``True`` (default, matches R ``recipes::step_impute_roll``),
            the window spans both sides of the missing point — imputed values
            depend on FUTURE observations, which is future-information leakage
            in a forecasting pipeline. Pass ``center=False`` for a trailing
            window (only past values), matching this repo's other leak-safety
            defaults (``StepHampel``'s ``center=False``, ``StepRolling``'s
            ``closed='left'``).
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    window: int = 5
    statistic: Any = None
    center: bool = True

    def __post_init__(self):
        self.statistic = _resolve_roll_statistic(self.statistic)

        # Validate window size
        if self.window < 3:
            raise ValueError("window must be at least 3")
        if self.window % 2 == 0:
            raise ValueError("window must be an odd integer")

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeRoll":
        """
        Prepare rolling window imputation step.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepImputeRoll ready to impute
        """
        # Determine columns to impute (default: numeric predictors with NaN,
        # outcome excluded — R-2 fix)
        cols = _resolve_impute_columns(self.columns, data)

        return PreparedStepImputeRoll(
            columns=cols,
            window=self.window,
            statistic=self.statistic,
            center=self.center,
        )


@dataclass
class PreparedStepImputeRoll:
    """
    Fitted rolling window imputation step.

    Attributes:
        columns: Columns to impute
        window: Window size
        statistic: Statistic function
        center: Whether the window spans both sides of the missing point
            (leaky, R-parity default) or only trailing/past values.
    """

    columns: List[str]
    window: int
    statistic: Any
    center: bool = True

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Impute missing values using rolling window statistic.

        Args:
            data: Data to transform

        Returns:
            DataFrame with imputed values
        """
        result = data.copy()

        for col in self.columns:
            if col not in result.columns:
                continue

            values = result[col].values.copy()
            missing_mask = pd.isna(values)

            if not missing_mask.any():
                continue

            # Get indices of missing values
            missing_indices = np.where(missing_mask)[0]

            # Calculate half window size
            half_window = self.window // 2

            # Impute each missing value
            for idx in missing_indices:
                if self.center:
                    # Calculate window bounds
                    # At edges, shift window toward center
                    start = max(0, idx - half_window)
                    end = min(len(values), idx + half_window + 1)

                    # Adjust if window is truncated at edges
                    if start == 0:
                        end = min(len(values), self.window)
                    elif end == len(values):
                        start = max(0, len(values) - self.window)

                    # Extract window values (excluding the current missing point)
                    window_values = np.concatenate([values[start:idx], values[idx + 1 : end]])
                else:
                    # Trailing window: only past values, never the future.
                    start = max(0, idx - self.window + 1)
                    window_values = values[start:idx]

                # Remove NaN values from window
                window_values_clean = window_values[~pd.isna(window_values)]

                # Compute statistic if there are non-missing values
                if len(window_values_clean) > 0:
                    values[idx] = self.statistic(window_values_clean)
                # If all values in window are missing, leave as NaN

            # Update result
            result[col] = values

        return result


_LOCF_DIRECTIONS = {"forward", "backward", "both"}


@dataclass
class StepImputeLocf:
    """Impute by carrying the last (or next) observed value across NaN gaps.

    ``direction='forward'`` (default) is last-observation-carried-forward
    (LOCF): it fills each gap with the most recent *prior* value and is causal /
    TS-leak-safe. ``direction='backward'`` (NOCB) and ``direction='both'``
    import FUTURE values into earlier rows and are train/test-leaky for
    forecasting — they emit a ``UserWarning`` at construction. ``group_by``
    resets the fill at each panel/series boundary so values never carry across
    series.

    Attributes:
        columns: Columns to impute (None = numeric predictors with NA; the
            outcome is excluded, per the default-selector policy).
        direction: 'forward' (LOCF, causal) | 'backward' (NOCB) | 'both'.
        max_gap: Maximum number of consecutive NaNs to fill (maps to pandas
            ffill/bfill ``limit``). None = unlimited.
        group_by: Optional panel/group id column(s); the fill resets per group.
    """

    columns: Union[None, str, List[str], Callable[[pd.DataFrame], List[str]]] = None
    direction: str = "forward"
    max_gap: Optional[int] = None
    group_by: Optional[Union[str, List[str]]] = None

    def __post_init__(self):
        if self.direction not in _LOCF_DIRECTIONS:
            raise ValueError(
                f"direction must be one of {sorted(_LOCF_DIRECTIONS)}; " f"got {self.direction!r}"
            )
        if self.max_gap is not None and self.max_gap < 1:
            raise ValueError("max_gap must be a positive integer or None")
        if self.direction in ("backward", "both"):
            import warnings

            warnings.warn(
                f"step_impute_locf(direction={self.direction!r}) carries FUTURE "
                "values backward into earlier rows. This is train/test-leaky for "
                "time-series forecasting; use direction='forward' for causal LOCF.",
                UserWarning,
                stacklevel=2,
            )

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepImputeLocf":
        # Determine columns to impute (default: numeric predictors with NaN,
        # outcome excluded — R-2 fix)
        cols = _resolve_impute_columns(self.columns, data)
        return PreparedStepImputeLocf(
            columns=cols,
            direction=self.direction,
            max_gap=self.max_gap,
            group_by=self.group_by,
        )


@dataclass
class PreparedStepImputeLocf:
    """Fitted LOCF / NOCB imputation step.

    Attributes:
        columns: Columns to impute
        direction: 'forward' | 'backward' | 'both'
        max_gap: ffill/bfill limit (None = unlimited)
        group_by: Panel/group id column(s), or None for a single series
    """

    columns: List[str]
    direction: str
    max_gap: Optional[int]
    group_by: Optional[Union[str, List[str]]] = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        from py_recipes.steps._panel_mixin import grouped_transform

        result = data.copy()

        def _fill(s: pd.Series) -> pd.Series:
            limit = self.max_gap  # None = unlimited
            if self.direction == "forward":
                return s.ffill(limit=limit)
            if self.direction == "backward":
                return s.bfill(limit=limit)
            # 'both': forward first (causal), then backward to clear leading NaNs
            return s.ffill(limit=limit).bfill(limit=limit)

        for col in self.columns:
            if col in result.columns:
                result[col] = grouped_transform(result, col, _fill, self.group_by)

        return result
