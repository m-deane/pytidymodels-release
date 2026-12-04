"""
Best Normalize step: cross-validated automatic selection of the best
normalizing transformation per predictor column.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Literal
import pandas as pd
import numpy as np
from scipy import stats as sp_stats

ALL_TRANSFORMS = [
    "yeo_johnson",
    "box_cox",
    "log1p",
    "sqrt",
    "arcsinh",
    "quantile_normal",
    "identity",
]


def _fit_transform(
    x: np.ndarray,
    transform: str,
    allow_box_cox_shift: bool = True,
) -> Dict[str, Any]:
    """
    Fit a normalizing transformation on data and return its parameters.

    Returns
    -------
    dict with keys:
        'transform' : str  - name of the transform
        'params'    : dict - fitted parameters needed for forward transform
        'success'   : bool - whether fitting succeeded
    """
    result: Dict[str, Any] = {"transform": transform, "params": {}, "success": False}
    x_clean = x[~np.isnan(x)]
    if len(x_clean) < 3:
        return result

    try:
        if transform == "identity":
            result["success"] = True

        elif transform == "yeo_johnson":
            _, lmbda = sp_stats.yeojohnson(x_clean)
            result["params"]["lmbda"] = lmbda
            result["success"] = True

        elif transform == "box_cox":
            if np.all(x_clean > 0):
                _, lmbda = sp_stats.boxcox(x_clean)
                result["params"]["lmbda"] = lmbda
                result["params"]["shift"] = 0.0
                result["success"] = True
            elif allow_box_cox_shift:
                shift = -np.min(x_clean) + 1.0
                shifted = x_clean + shift
                _, lmbda = sp_stats.boxcox(shifted)
                result["params"]["lmbda"] = lmbda
                result["params"]["shift"] = shift
                result["success"] = True

        elif transform == "log1p":
            if np.all(x_clean >= 0):
                result["success"] = True
            # else cannot apply log1p to negative values

        elif transform == "sqrt":
            if np.all(x_clean >= 0):
                result["success"] = True

        elif transform == "arcsinh":
            result["success"] = True

        elif transform == "quantile_normal":
            # Store sorted training values for interpolation
            sorted_vals = np.sort(x_clean)
            n = len(sorted_vals)
            # Empirical quantile positions (using the Hazen plotting position)
            quantile_positions = (np.arange(1, n + 1) - 0.5) / n
            # Map to standard normal
            normal_vals = sp_stats.norm.ppf(quantile_positions)
            # Clip extreme values
            normal_vals = np.clip(normal_vals, -6, 6)
            result["params"]["sorted_vals"] = sorted_vals
            result["params"]["normal_vals"] = normal_vals
            result["success"] = True

    except (ValueError, np.linalg.LinAlgError, ZeroDivisionError):
        # L-R4: narrowed from bare `except Exception` so genuine bugs surface.
        # Expected failures: scipy rejecting non-positive data for box_cox,
        # degenerate inputs producing singular matrices, or zero-variance
        # data triggering division by zero.
        result["success"] = False

    return result


def _apply_transform(
    x: np.ndarray,
    fit_result: Dict[str, Any],
) -> np.ndarray:
    """Apply a fitted transformation to data."""
    transform = fit_result["transform"]
    params = fit_result["params"]
    out = np.full_like(x, np.nan, dtype=float)
    mask = ~np.isnan(x)
    x_clean = x[mask]

    if len(x_clean) == 0:
        return out

    if transform == "identity":
        out[mask] = x_clean

    elif transform == "yeo_johnson":
        out[mask] = sp_stats.yeojohnson(x_clean, lmbda=params["lmbda"])

    elif transform == "box_cox":
        shifted = x_clean + params.get("shift", 0.0)
        # Clamp to positive for safety
        shifted = np.maximum(shifted, 1e-10)
        out[mask] = sp_stats.boxcox(shifted, lmbda=params["lmbda"])

    elif transform == "log1p":
        # Clamp to >= 0
        out[mask] = np.log1p(np.maximum(x_clean, 0.0))

    elif transform == "sqrt":
        out[mask] = np.sqrt(np.maximum(x_clean, 0.0))

    elif transform == "arcsinh":
        out[mask] = np.arcsinh(x_clean)

    elif transform == "quantile_normal":
        sorted_vals = params["sorted_vals"]
        normal_vals = params["normal_vals"]
        # Interpolate: map new x values to normal quantiles
        transformed = np.interp(x_clean, sorted_vals, normal_vals)
        out[mask] = transformed

    return out


def _normality_score(
    x: np.ndarray,
    test: str = "shapiro",
) -> float:
    """
    Compute a normality score (higher = more normal).

    For Shapiro-Wilk and D'Agostino, we use the p-value (higher = more normal).
    For Anderson-Darling, we use negative statistic (less negative = more normal).
    """
    x_clean = x[~np.isnan(x)]
    if len(x_clean) < 8:
        return 0.0
    # Shapiro-Wilk has a sample size limit of 5000
    if len(x_clean) > 5000:
        x_clean = np.random.default_rng(42).choice(x_clean, 5000, replace=False)

    try:
        if test == "shapiro":
            _, p = sp_stats.shapiro(x_clean)
            return p
        elif test == "dagostino":
            _, p = sp_stats.normaltest(x_clean)
            return p
        elif test == "anderson":
            result = sp_stats.anderson(x_clean, dist="norm")
            # Return negative statistic so higher = more normal
            return -result.statistic
        else:
            raise ValueError(f"Unknown normality test: {test}")
    except (ValueError, np.linalg.LinAlgError):
        # L-R4: narrowed from bare `except Exception`. scipy can raise
        # ValueError on degenerate samples (all-constant, too few distinct
        # values); LinAlgError for singular covariance matrices.
        return 0.0


@dataclass
class StepBestNormalize:
    """Automatically select the best normalizing transformation per column.

    For each selected predictor, tries multiple normalizing transformations
    and selects the one that produces the most normal-looking output via
    cross-validated normality testing. This is a data-adaptive version of
    step_normalize/step_scale that doesn't require the user to guess
    which transformation is appropriate.

    Parameters
    ----------
    columns : list of str or selector, optional
        Numeric columns to transform. Default: all numeric predictors.
    transforms : list of str, optional
        Candidate transformations to try. Default: all of them.
        Options: 'yeo_johnson', 'box_cox', 'log1p', 'sqrt', 'arcsinh',
        'quantile_normal', 'identity' (no transform).
    cv_folds : int, default=5
        Number of CV folds for transformation selection.
    cv_type : {"timeseries", "kfold", "blocked"}, default "timeseries"
        How rows are split to score each candidate transform. ``"timeseries"``
        (expanding window) and ``"blocked"`` (contiguous blocks) fit each fold's
        transform only on rows before its test rows, so time-ordered data never
        scores a transform on the future. ``"kfold"`` shuffles the rows and warns.
    date_col : str, optional
        Column that gives the time order. When set, rows are sorted by it before
        the folds are cut, and it is never transformed. When omitted, the row
        order of the data is taken as time order (as ``step_lag`` does).
    normality_test : str, default='shapiro'
        Test statistic for normality: 'shapiro', 'dagostino', 'anderson'.
    standardize : bool, default=True
        Whether to z-score after transformation.
    allow_box_cox_shift : bool, default=True
        Whether to shift data to be positive for Box-Cox.
    skip : bool, default=False
        Skip this step during prep/bake.
    id : str, optional
        Unique identifier for this step.
    """

    columns: Union[None, str, List[str], Callable] = None
    transforms: Optional[List[str]] = None
    cv_folds: int = 5
    cv_type: str = "timeseries"
    date_col: Optional[str] = None
    normality_test: str = "shapiro"
    standardize: bool = True
    allow_box_cox_shift: bool = True
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _best_fits: Dict[str, Dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _standardize_params: Dict[str, Dict[str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _resolved_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.cv_folds < 2:
            raise ValueError(f"cv_folds must be >= 2, got {self.cv_folds}")
        if self.cv_type not in ("kfold", "timeseries", "blocked"):
            raise ValueError(
                f"cv_type must be 'kfold', 'timeseries', or 'blocked', got '{self.cv_type}'"
            )
        if self.normality_test not in ("shapiro", "dagostino", "anderson"):
            raise ValueError(
                f"normality_test must be 'shapiro', 'dagostino', or 'anderson', "
                f"got '{self.normality_test}'"
            )
        if self.transforms is not None:
            for t in self.transforms:
                if t not in ALL_TRANSFORMS:
                    raise ValueError(f"Unknown transform '{t}'. Choose from: {ALL_TRANSFORMS}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare step: select best transformation per column via CV.

        Parameters
        ----------
        data : DataFrame
            Training data.
        training : bool
            Whether this is training data.

        Returns
        -------
        self (new instance with prepared state)
        """
        if self.skip or not training:
            return self

        from py_recipes.selectors import resolve_selector

        if self.date_col is not None:
            if self.date_col not in data.columns:
                raise ValueError(
                    f"StepBestNormalize: date_col {self.date_col!r} is not a column of the "
                    "training data."
                )
            # sort_values returns a new frame without the _recipe_outcome
            # attribute, so carry it across or the outcome would be transformed.
            outcome_attr = getattr(data, "_recipe_outcome", None)
            data = data.sort_values(self.date_col, kind="mergesort")
            if outcome_attr is not None:
                data._recipe_outcome = outcome_attr  # type: ignore[attr-defined]

        if self.columns is None:
            # Exclude the outcome column so we don't transform the target
            # (which would break downstream model fitting and metric calc).
            outcome = getattr(data, "_recipe_outcome", None)
            cols = [
                c
                for c in data.columns
                if pd.api.types.is_numeric_dtype(data[c]) and c not in (outcome, self.date_col)
            ]
        else:
            cols = resolve_selector(self.columns, data)
            cols = [
                c for c in cols if pd.api.types.is_numeric_dtype(data[c]) and c != self.date_col
            ]

        if len(cols) == 0:
            raise ValueError("No numeric columns found for normalization")

        candidate_transforms = self.transforms if self.transforms else ALL_TRANSFORMS

        # Transform scoring uses a shuffled K-fold internally (not forward-chaining).
        # The leakage impact is limited to picking a monotonic normalization rather
        # than features/coefficients, but surface it so the "train-data-only" contract
        # stays honest for time-ordered data.
        if str(self.cv_type).lower() == "kfold":
            from py_recipes.utils.cv_utils import warn_non_timeseries_cv

            warn_non_timeseries_cv(
                "StepBestNormalize",
                detail="Transform selection uses a shuffled K-fold, so it is not "
                "forward-chaining for time-ordered data. Pass cv_type='timeseries' "
                "for a time-safe split.",
            )

        best_fits = {}
        standardize_params = {}

        for col in cols:
            x = data[col].values.astype(float)
            x_clean = x[~np.isnan(x)]

            if len(x_clean) < 8:
                # Too little data: use identity
                fit_result = _fit_transform(x_clean, "identity")
                best_fits[col] = fit_result
                if self.standardize:
                    standardize_params[col] = {
                        "mean": float(np.mean(x_clean)) if len(x_clean) > 0 else 0.0,
                        "std": float(np.std(x_clean, ddof=1)) if len(x_clean) > 1 else 1.0,
                    }
                continue

            # Cross-validated normality scoring
            best_score = -np.inf
            best_transform = "identity"

            for t in candidate_transforms:
                # Quick check if transform is applicable
                test_fit = _fit_transform(x_clean, t, self.allow_box_cox_shift)
                if not test_fit["success"]:
                    continue

                # K-fold cross-validation
                # M-R3: intentionally re-seed rng per transform so that every
                # candidate transformation sees the same fold split. This is
                # required for a fair comparison — otherwise a lucky shuffle
                # could bias the transform selection. Different columns and
                # different runs still produce identical splits by design.
                n_folds = min(self.cv_folds, max(2, len(x_clean) // 3))
                if str(self.cv_type).lower() == "kfold":
                    rng = np.random.default_rng(42)
                    indices = np.arange(len(x_clean))
                    rng.shuffle(indices)
                    fold_sizes = np.full(n_folds, len(x_clean) // n_folds, dtype=int)
                    fold_sizes[: len(x_clean) % n_folds] += 1
                    fold_indices = np.split(indices, np.cumsum(fold_sizes)[:-1])
                    # Lazy generator: only one fold's train indices exist at a time,
                    # so peak index memory stays O(n) whatever cv_folds is.
                    fold_pairs = (
                        (
                            np.concatenate([fold_indices[j] for j in range(n_folds) if j != k]),
                            fold_indices[k],
                        )
                        for k in range(n_folds)
                    )
                else:
                    from py_recipes.utils.cv_utils import resolve_cv_splitter

                    splitter = resolve_cv_splitter(
                        cv_type=self.cv_type,
                        n_splits=n_folds,
                        step_name="StepBestNormalize",
                        warn_on_leaky=False,
                    )
                    # Use the splitter's own train/test pairs: each fold trains only on
                    # rows before its test rows (no look-ahead).
                    dummy = np.zeros(len(x_clean))
                    if splitter.get_n_splits(dummy) < 2:
                        continue
                    # Lazy generator, as above: one fold's indices at a time.
                    fold_pairs = (
                        (np.asarray(train_idx), np.asarray(test_idx))
                        for train_idx, test_idx in splitter.split(dummy)
                    )

                fold_scores = []
                for train_idx, test_idx in fold_pairs:
                    x_train = x_clean[train_idx]
                    x_test = x_clean[test_idx]

                    if len(x_train) < 3 or len(x_test) < 3:
                        continue

                    # Fit on train fold
                    fold_fit = _fit_transform(x_train, t, self.allow_box_cox_shift)
                    if not fold_fit["success"]:
                        continue

                    # Apply to test fold
                    transformed = _apply_transform(x_test, fold_fit)
                    clean_transformed = transformed[~np.isnan(transformed)]

                    if len(clean_transformed) < 8:
                        continue

                    score = _normality_score(clean_transformed, self.normality_test)
                    fold_scores.append(score)

                if len(fold_scores) > 0:
                    avg_score = np.mean(fold_scores)
                    if avg_score > best_score:
                        best_score = avg_score
                        best_transform = t

            # Refit the winning transform on full training data
            final_fit = _fit_transform(x_clean, best_transform, self.allow_box_cox_shift)
            if not final_fit["success"]:
                # Fallback to identity
                final_fit = _fit_transform(x_clean, "identity")
            best_fits[col] = final_fit

            # Compute standardization parameters on transformed training data
            if self.standardize:
                transformed_full = _apply_transform(x_clean, final_fit)
                clean_t = transformed_full[~np.isnan(transformed_full)]
                standardize_params[col] = {
                    "mean": float(np.mean(clean_t)) if len(clean_t) > 0 else 0.0,
                    "std": max(float(np.std(clean_t, ddof=1)), 1e-10) if len(clean_t) > 1 else 1.0,
                }

        prepared = replace(self)
        prepared._best_fits = best_fits
        prepared._standardize_params = standardize_params
        prepared._resolved_columns = cols
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the stored winning transformation per column.

        Parameters
        ----------
        data : DataFrame
            Data to transform.

        Returns
        -------
        DataFrame
            Transformed data with normalized columns.
        """
        if self.skip or not self._is_prepared:
            return data.copy()

        result = data.copy()

        for col in self._resolved_columns:
            if col not in result.columns:
                continue

            x = result[col].values.astype(float)
            fit_result = self._best_fits.get(col)
            if fit_result is None:
                continue

            transformed = _apply_transform(x, fit_result)

            if self.standardize and col in self._standardize_params:
                params = self._standardize_params[col]
                transformed = (transformed - params["mean"]) / params["std"]

            result[col] = transformed

        return result

    def get_best_transforms(self) -> Dict[str, str]:
        """
        Get the best transformation selected for each column.

        Returns
        -------
        dict
            Mapping from column name to selected transformation name.
        """
        if not self._is_prepared:
            raise ValueError("Step must be prepared before accessing transforms")
        return {col: fit["transform"] for col, fit in self._best_fits.items()}
