"""
Advanced feature selection steps for py-recipes (Phase 3).

These steps provide sophisticated feature selection techniques including:
- VIF-based multicollinearity removal
- P-value based selection from statistical models
- Stability selection
- Leave-One-Feature-Out importance
- Granger causality for feature selection
- Stepwise regression
- Probe feature selection
"""

import inspect
from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Literal
import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import warnings
from py_recipes.utils.cv_utils import BlockedTimeSeriesSplit, resolve_cv_splitter


def _standard_vifs(exog: np.ndarray):
    """VIFs for every column, matching ``variance_inflation_factor``.

    statsmodels standardizes each column (mean 0, population standard
    deviation 1) and then takes ``1 / (1 - R²)`` from the auxiliary
    regression of that column on the others. For a full-rank standardized
    matrix that value is the corresponding diagonal of the inverse
    correlation matrix, so one ``p × p`` inversion replaces ``p`` OLS fits.

    Returns ``None`` when a column is constant or the correlation matrix
    cannot be inverted. The caller then uses the per-column statsmodels
    routine, which is also what ``method='ts'`` keeps.
    """
    exog = np.asarray(exog, dtype=float)
    if exog.ndim != 2 or exog.shape[1] < 2:
        return None
    stds = np.std(exog, axis=0)
    if not np.all(stds > 1e-10):
        return None
    means = np.mean(exog, axis=0)
    working = (exog - means) / stds
    gram = working.T @ working
    scale = np.sqrt(np.clip(np.diag(gram), 0.0, None))
    if np.any(scale == 0.0):
        return None
    corr = gram / np.outer(scale, scale)
    corr = (corr + corr.T) * 0.5
    try:
        inverse = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        return None
    vifs = np.diag(inverse)
    if not np.all(np.isfinite(vifs)) or np.any(vifs < 0.0):
        return None
    return vifs


def _granger_call_kwargs(grangercausalitytests, **kwargs):
    """Pass ``verbose=False`` only when this statsmodels still accepts it.

    0.15 removed the argument. Older releases (what Python 3.9 still
    installs) print the full test unless it is set.
    """
    if "verbose" in inspect.signature(grangercausalitytests).parameters:
        kwargs["verbose"] = False
    return kwargs


def _is_binary_outcome(y: pd.Series) -> bool:
    """Detect whether ``y`` looks like a binary classification target.

    Object/category/bool dtypes are always treated as classification. For
    numeric dtypes, only a target whose full set of distinct non-null values
    is a subset of ``{0, 1}`` counts as binary — a *low unique-value count*
    alone is not sufficient, since real-valued (e.g. financial/time-series)
    targets routinely have few distinct values in a small sample without
    being categorical. Using cardinality alone as the signal misclassifies
    continuous low-cardinality targets as logistic, which then fails at
    model-fit time (statsmodels ``Logit`` requires endog in [0, 1]).
    """
    if y.dtype == "object" or isinstance(y.dtype, pd.CategoricalDtype) or y.dtype == bool:
        return True
    uniques = set(pd.Series(y).dropna().unique().tolist())
    if len(uniques) == 0:
        return False
    return uniques.issubset({0, 1, 0.0, 1.0})


@dataclass
class StepVif:
    """
    Remove features with high Variance Inflation Factor (VIF).

    VIF measures multicollinearity by quantifying how much the variance of a
    coefficient is inflated due to collinearity with other features. Features
    with VIF > threshold are iteratively removed until all remaining features
    have VIF <= threshold.

    Parameters
    ----------
    threshold : float, default=10.0
        VIF threshold. Features with VIF > threshold are removed.
        Common guidelines: VIF < 5 (stringent), VIF < 10 (moderate)
    columns : selector, optional
        Which columns to check for VIF. If None, uses all numeric columns
    outcome : str, optional
        Name of outcome variable (excluded from VIF calculation)
    method : {'standard', 'ts'}, default='standard'
        VIF computation method.
        - 'standard': OLS auxiliary regressions (default, existing behaviour).
        - 'ts': HAC-corrected VIF. Each auxiliary regression is fitted with
          ``cov_type='HAC'`` (Newey-West with auto lag selection) so the R²
          used to derive VIF is robust to serial correlation in time-series data.
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> rec = recipe().step_vif(threshold=10.0, outcome='target')
    >>> rec = recipe().step_vif(threshold=5.0)  # Stricter threshold
    >>> rec = recipe().step_vif(threshold=5.0, method='ts')  # HAC-corrected for TS

    Notes
    -----
    VIF for feature i is calculated as: VIF_i = 1 / (1 - R²_i)
    where R²_i is from regressing feature i on all other features.

    VIF = 1: No correlation with other features
    VIF = 5: R² = 0.8 (moderate multicollinearity)
    VIF = 10: R² = 0.9 (high multicollinearity)

    For ``method='ts'`` the R² is extracted from the HAC-fitted residuals,
    giving a variance-robust collinearity measure suitable for autocorrelated series.
    """

    threshold: float = 10.0
    columns: Union[None, str, List[str], Callable] = None
    outcome: Optional[str] = None
    method: str = "standard"
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _vif_scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _removed_features: List[str] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.threshold <= 0:
            raise ValueError(f"threshold must be positive, got {self.threshold}")
        if self.method not in ("standard", "ts"):
            raise ValueError(f"method must be 'standard' or 'ts', got '{self.method}'")

    def _compute_vif_standard(self, X_subset: np.ndarray, feature_idx: int) -> float:
        """Compute VIF for one feature using standard OLS auxiliary regression."""
        from statsmodels.stats.outliers_influence import variance_inflation_factor

        return variance_inflation_factor(X_subset, feature_idx)

    def _compute_vif_hac(self, X_df: pd.DataFrame, feature: str) -> float:
        """Compute HAC-corrected VIF for one feature using Newey-West covariance.

        Fits ``feature ~ other_features`` via OLS with ``cov_type='HAC'``.
        The VIF is derived as ``1 / (1 - R²)`` where R² comes from the HAC fit.
        ``maxlags=None`` lets statsmodels auto-select the Newey-West lag truncation.
        """
        import statsmodels.regression.linear_model as sm_lm

        other_cols = [c for c in X_df.columns if c != feature]
        if len(other_cols) == 0:
            return 1.0  # Only one feature — no collinearity possible

        y_vec = X_df[feature].values
        X_mat = X_df[other_cols].values

        # Add intercept manually
        X_with_const = np.column_stack([np.ones(len(y_vec)), X_mat])

        try:
            res = sm_lm.OLS(y_vec, X_with_const).fit(cov_type="HAC", cov_kwds={"maxlags": None})
            r2 = res.rsquared
            # Clamp R² to [0, 1) to avoid division by zero / negative VIF
            r2 = max(0.0, min(r2, 1.0 - 1e-10))
            return 1.0 / (1.0 - r2)
        except Exception:
            return float("inf")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by calculating VIF and removing high VIF features."""
        if self.skip or not training:
            return self

        from py_recipes.selectors import resolve_step_columns

        # Prefer an explicit outcome=, otherwise inherit the recipe formula
        # outcome stamped by Recipe.prep() as data._recipe_outcome. Without this
        # the target enters the VIF matrix and can knock out true predictors that
        # are merely correlated with y (ultrareview REC-VIF).
        outcome = self.outcome or getattr(data, "_recipe_outcome", None)

        # Resolve columns to check (selectors + default numeric predictors).
        if self.columns is None:
            check_cols = list(resolve_step_columns(None, data))
        elif isinstance(self.columns, str):
            check_cols = [self.columns] if self.columns in data.columns else []
        else:
            check_cols = list(resolve_step_columns(self.columns, data))

        # Remove outcome if accidentally included. Callable selectors (e.g.
        # all_numeric_predictors()) are invoked with `data` only and cannot see
        # the outcome, so they return it as a candidate. Without this guard the
        # outcome competes in (and can be removed by, or remove other predictors
        # from) the VIF prune, corrupting a downstream formula that references
        # the dropped predictors. Mirrors the step_select_* family convention.
        if outcome is not None:
            check_cols = [c for c in check_cols if c != outcome]

        if len(check_cols) == 0:
            warnings.warn("No columns to check for VIF")
            prepared = replace(self, outcome=outcome)

            prepared._selected_features = []

            prepared._is_prepared = True

            return prepared

        # Get data for VIF calculation
        X = data[check_cols].copy()

        # Remove any non-numeric columns
        X = X.select_dtypes(include=[np.number])

        # Handle missing values (drop rows with any NaN)
        X = X.dropna()

        if X.shape[0] < 2 or X.shape[1] < 2:
            warnings.warn(
                "VIF needs at least 2 numeric columns and 2 complete rows; got "
                f"{X.shape[1]} column(s) and {X.shape[0]} complete row(s). "
                "Keeping all columns."
            )
            prepared = replace(self, outcome=outcome)
            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Iteratively remove features with highest VIF
        remaining_features = list(X.columns)
        removed_features = []
        vif_history = {}

        while len(remaining_features) > 1:
            # Calculate VIF for all remaining features
            X_subset = X[remaining_features].values

            # Check for constant columns or perfect multicollinearity
            rank = np.linalg.matrix_rank(X_subset)
            if rank < X_subset.shape[1]:
                # Rank-deficient: at least one exact (or near-exact) linear
                # dependency exists among `remaining_features`, but not
                # necessarily among ALL of them. Identify which features
                # actually participate in the dependency via the null space
                # of X_subset (right singular vectors whose singular value
                # is ~0), then break the tie by lowest variance ONLY within
                # that implicated subset. Scoring all remaining features'
                # variances (as before) could discard an independent,
                # low-variance, genuinely predictive column while a truly
                # redundant duplicate survives.
                _, _, Vt = np.linalg.svd(X_subset, full_matrices=True)
                null_vectors = Vt[rank:]  # (n_features - rank, n_features)
                loadings = np.abs(null_vectors).max(axis=0)
                max_loading = loadings.max() if loadings.size else 0.0
                tol = 0.01 * max_loading
                collinear_features = [
                    f for f, load in zip(remaining_features, loadings) if load > tol
                ]
                if not collinear_features:
                    # Safety net: should not happen given rank < n_features,
                    # but never silently fall back to scoring every column.
                    collinear_features = remaining_features

                variances = X[collinear_features].var()
                remove_feature = variances.idxmin()
                vif_history[remove_feature] = float("inf")
                remaining_features.remove(remove_feature)
                removed_features.append(remove_feature)
                continue

            vifs = {}
            max_vif = 0
            max_vif_feature = None
            batch = None if self.method == "ts" else _standard_vifs(X_subset)

            if batch is not None:
                for feature, vif in zip(remaining_features, batch):
                    vif = float(vif)
                    vifs[feature] = vif
                    if vif > max_vif:
                        max_vif = vif
                        max_vif_feature = feature
            else:
                for i, feature in enumerate(remaining_features):
                    try:
                        if self.method == "ts":
                            vif = self._compute_vif_hac(X[remaining_features], feature)
                        else:
                            vif = self._compute_vif_standard(X_subset, i)
                        vifs[feature] = vif
                        if vif > max_vif:
                            max_vif = vif
                            max_vif_feature = feature
                    except Exception:
                        # If VIF calculation fails, assume infinite VIF
                        vifs[feature] = float("inf")
                        max_vif = float("inf")
                        max_vif_feature = feature

            # Store VIF scores
            vif_history.update(vifs)

            # Check if all VIFs are below threshold
            if max_vif <= self.threshold:
                break

            # Remove feature with highest VIF
            if max_vif_feature is not None:
                remaining_features.remove(max_vif_feature)
                removed_features.append(max_vif_feature)

        prepared = replace(self, outcome=outcome)
        prepared._selected_features = remaining_features
        prepared._vif_scores = vif_history
        prepared._removed_features = removed_features
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply VIF-based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome (use set to avoid duplicates)
        cols_to_keep = set(self._selected_features)

        # Add outcome if present (explicit or inherited from recipe context at prep)
        outcome = self.outcome or getattr(data, "_recipe_outcome", None)
        if outcome and outcome in result.columns:
            cols_to_keep.add(outcome)

        # Keep all columns that weren't checked for VIF
        all_original_cols = set(data.columns)
        checked_cols = set(self._selected_features + self._removed_features)
        unchecked_cols = all_original_cols - checked_cols
        cols_to_keep.update(unchecked_cols)

        # Select columns (preserve order from original data)
        cols_to_keep_list = [c for c in data.columns if c in cols_to_keep]
        result = result[cols_to_keep_list]

        return result


@dataclass
class StepPvalue:
    """
    Select features based on p-values from statistical models.

    Fits a linear or logistic regression model and selects features with
    p-values below the threshold. Uses proper statistical inference via
    statsmodels for accurate p-value calculation.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    threshold : float, default=0.05
        P-value threshold. Features with p-value < threshold are selected
        (or adjusted p-value when ``fdr_method`` is set).
    model_type : {'auto', 'linear', 'logistic'}, default='auto'
        Type of model to fit. 'auto' detects based on outcome
    fdr_method : {'bh', 'by'}, default='by'
        Multiple-testing correction method. 'by' (Benjamini-Yekutieli 2001)
        controls FDR under arbitrary dependence — the correct choice for
        financial/time-series data with correlated test statistics. 'bh'
        (Benjamini-Hochberg 1995) is only valid under PRDS; it over-rejects
        under long/short factor pairs and sector blocks.
        Adjusted p-values are computed via
        ``statsmodels.stats.multitest.multipletests``.
    columns : selector, optional
        Which columns to test. If None, uses all numeric columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> rec = recipe().step_pvalue(outcome='target', threshold=0.05)
    >>> rec = recipe().step_pvalue(outcome='target', threshold=0.05, fdr_method='bh')
    >>> rec = recipe().step_pvalue(outcome='species', model_type='logistic', threshold=0.01)

    Notes
    -----
    This step requires the outcome to be present in the data during prep.
    P-values test the null hypothesis that a feature's coefficient is zero.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: float = 0.05
    model_type: Literal["auto", "linear", "logistic"] = "auto"
    fdr_method: Optional[str] = "by"
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _pvalues: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _adjusted_pvalues: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if not (0 < self.threshold <= 1):
            raise ValueError(f"threshold must be in (0, 1], got {self.threshold}")
        if self.fdr_method is not None and self.fdr_method not in ("bh", "by"):
            raise ValueError(f"fdr_method must be 'bh', 'by', or None, got '{self.fdr_method!r}'")
        if self.fdr_method == "bh":
            warnings.warn(
                "fdr_method='bh' over-rejects under negative test-statistic dependence "
                "(long/short pairs, sector blocks). Use fdr_method='by' for time-series data.",
                DeprecationWarning,
                stacklevel=2,
            )

    def _apply_fdr(self, pvalues: Dict[str, float]) -> Dict[str, float]:
        """Return adjusted p-values, or raw p-values if fdr_method is None."""
        if self.fdr_method is None or len(pvalues) == 0:
            return dict(pvalues)

        from statsmodels.stats.multitest import multipletests

        sm_method = "fdr_bh" if self.fdr_method == "bh" else "fdr_by"

        features = list(pvalues.keys())
        raw_pvals = np.array([pvalues[f] for f in features])

        _, adj_pvals, _, _ = multipletests(raw_pvals, method=sm_method)
        return dict(zip(features, adj_pvals))

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by fitting model and extracting p-values."""
        if self.skip or not training:
            return self

        import statsmodels.api as sm

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to test
        if self.columns is None:
            test_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            test_cols = [self.columns]
        elif callable(self.columns):
            test_cols = self.columns(data)
        else:
            test_cols = self.columns

        if len(test_cols) == 0:
            warnings.warn("No columns to test for p-values")
            prepared = replace(self)

            prepared._selected_features = []

            prepared._is_prepared = True

            return prepared

        # Get predictor data
        X = data[test_cols].copy()

        # Remove non-numeric columns
        X = X.select_dtypes(include=[np.number])

        # Handle missing values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X_clean = X[valid_idx]
        y_clean = y[valid_idx]

        if X_clean.shape[0] < 2:
            warnings.warn("Insufficient data for p-value calculation")
            prepared = replace(self)

            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Add intercept
        X_clean = sm.add_constant(X_clean)

        # Determine model type
        if self.model_type == "auto":
            # Detect based on outcome (dtype/binary-value check, not raw cardinality —
            # a continuous target can legitimately have few distinct values)
            if _is_binary_outcome(y_clean):
                model_type = "logistic"
            else:
                model_type = "linear"
        else:
            model_type = self.model_type

        # Fit model
        try:
            if model_type == "logistic":
                model = sm.Logit(y_clean, X_clean)
            else:
                model = sm.OLS(y_clean, X_clean)

            result = model.fit(disp=False)

            # Extract raw p-values (skip intercept)
            pvalues = {}
            for col in test_cols:
                if col in result.pvalues.index:
                    pvalues[col] = result.pvalues[col]
                else:
                    pvalues[col] = 1.0  # Not in model

            # Apply FDR correction (always applied — fdr_method is mandatory)
            adjusted_pvalues = self._apply_fdr(pvalues)

            # Threshold on adjusted p-values
            selected_features = [
                col for col, pval in adjusted_pvalues.items() if pval < self.threshold
            ]

            if len(selected_features) == 0:
                warnings.warn(
                    f"No features have p-value < {self.threshold}. "
                    f"Consider increasing threshold."
                )
                selected_features = list(X.columns)

            prepared = replace(self)

            prepared._selected_features = selected_features

            prepared._pvalues = pvalues

            prepared._adjusted_pvalues = adjusted_pvalues

            prepared._is_prepared = True

            return prepared

        except Exception as e:
            warnings.warn(f"Model fitting failed: {e}. Keeping all features.")
            prepared = replace(self)
            prepared._selected_features = list(X.columns)
            prepared._pvalues = {}
            prepared._adjusted_pvalues = {}
            prepared._is_prepared = True
            return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply p-value based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = self._selected_features.copy()
        if self.outcome in result.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        # Select columns
        result = result[[c for c in cols_to_keep if c in result.columns]]

        return result


def _run_one_bootstrap(
    seed: int,
    X_clean_values: np.ndarray,
    y_clean_values: np.ndarray,
    col_names: list,
    sample_fraction: float,
    n_select: int,
    estimator,
    cv_type: str,
    block_size: Optional[int],
) -> Optional[list]:
    """Run one bootstrap iteration for StepSelectStability.

    Serialisation-safe: receives numpy arrays and primitive types only so that
    joblib's loky backend can pickle arguments without issue.

    Returns
    -------
    list[str] | None
        - On success: the list of selected column names for this bootstrap
          sample (possibly empty if ``n_select == 0``).
        - ``None``: the estimator fit *failed* on this particular bootstrap
          sample (e.g. a degenerate/collinear resample). STABSEL-1: a failed
          iteration must be **excluded from the stability-frequency denominator**
          rather than counted as a zero-selection iteration — otherwise every
          feature's frequency is silently deflated.

    Raises
    ------
    TypeError
        If the supplied estimator exposes neither ``feature_importances_`` nor
        ``coef_`` after fitting. This is a *configuration* error (deterministic
        across all bootstraps), so it is surfaced rather than swallowed.
    """
    from sklearn.base import clone as sk_clone
    from sklearn.exceptions import NotFittedError
    import numpy as np

    rng = np.random.RandomState(seed)
    n_samples = len(X_clean_values)
    n_sample_size = int(n_samples * sample_fraction)

    # --- replicate _get_bootstrap_indices logic inline ---
    if cv_type == "kfold":
        sample_idx = rng.choice(n_samples, size=n_sample_size, replace=True)
    else:
        # Block bootstrap for time series
        effective_block = block_size if block_size else max(1, int(n_samples ** (1 / 3)))
        n_blocks = (n_sample_size + effective_block - 1) // effective_block
        max_start = max(1, n_samples - effective_block + 1)
        block_starts = rng.choice(max_start, size=n_blocks, replace=True)
        indices = []
        for start in block_starts:
            end = min(start + effective_block, n_samples)
            indices.extend(range(start, end))
            if len(indices) >= n_sample_size:
                break
        sample_idx = np.array(indices[:n_sample_size])

    X_boot = X_clean_values[sample_idx]
    y_boot = y_clean_values[sample_idx]

    est_clone = sk_clone(estimator)
    try:
        est_clone.fit(X_boot, y_boot)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError, NotFittedError):
        # Genuine fit failure on this resample (e.g. singular/collinear sample,
        # all-NaN column after subsampling). Signal "excluded" so the caller
        # drops this iteration from the denominator (STABSEL-1).
        return None

    if hasattr(est_clone, "feature_importances_"):
        importances = est_clone.feature_importances_
    elif hasattr(est_clone, "coef_"):
        importances = np.abs(est_clone.coef_).flatten()
    else:
        # Deterministic misconfiguration — fail loudly instead of returning []
        # for every bootstrap (which would deflate all frequencies to 0).
        raise TypeError(
            f"Estimator {type(estimator).__name__} exposes neither "
            "'feature_importances_' nor 'coef_'; cannot rank features for "
            "stability selection."
        )

    top_indices = np.argsort(importances)[-n_select:]
    return [col_names[idx] for idx in top_indices]


@dataclass
class StepSelectStability:
    """
    Stability selection for robust feature selection.

    Performs feature selection on multiple bootstrap samples of the data and
    selects features that appear frequently across samples. This provides more
    robust feature selection than single-sample methods.

    IMPORTANT: By default, uses time series-aware block bootstrap (cv_type='timeseries')
    to preserve temporal structure and prevent data leakage. Block bootstrap samples
    contiguous blocks of time points rather than individual observations.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    threshold : float, default=0.8
        Selection frequency threshold (0-1). Features selected in at least
        this fraction of bootstrap samples are kept
    n_bootstrap : int, default=100
        Number of bootstrap samples
    sample_fraction : float, default=0.5
        Fraction of data to use in each bootstrap sample
    estimator : estimator, optional
        Sklearn estimator with feature_importances_ or coef_ attribute.
        If None, uses RandomForest (auto-detects regression/classification)
    n_features_per_bootstrap : int, optional
        Number of features to select in each bootstrap. If None, uses half
    cv_type : str, default='timeseries'
        Type of bootstrap sampling:
        - 'timeseries': Block bootstrap (default, preserves temporal structure)
        - 'blocked': Block bootstrap with gap between blocks
        - 'kfold': Standard random bootstrap (use only for non-time-series data)
    block_size : int, optional
        Size of blocks for block bootstrap. If None, auto-calculated as
        n_samples^(1/3) which is optimal for many time series.
    columns : selector, optional
        Which columns to test. If None, uses all numeric columns
    random_state : int, optional
        Random seed for reproducibility
    n_jobs : int, optional
        Number of parallel jobs for the bootstrap loop. None = 1 (sequential).
        -1 = all cores. -2 = all cores minus one.
        Default: None (sequential, preserving existing behaviour).
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> # Default: uses block bootstrap for time series data
    >>> rec = recipe().step_select_stability(
    ...     outcome='target', threshold=0.8, n_bootstrap=100
    ... )
    >>>
    >>> # Use standard bootstrap for non-time-series data
    >>> rec = recipe().step_select_stability(
    ...     outcome='target', threshold=0.6, cv_type='kfold'
    ... )
    >>>
    >>> # Specify block size for time series
    >>> rec = recipe().step_select_stability(
    ...     outcome='target', threshold=0.7, cv_type='timeseries', block_size=20
    ... )

    Notes
    -----
    Stability selection provides theoretical guarantees on false discovery rate
    when combined with appropriate thresholds. See Meinshausen & Bühlmann (2010).

    For time series data, block bootstrap (Künsch, 1989) preserves temporal
    dependencies by sampling contiguous blocks rather than individual observations.
    """

    # ARCH-02: declared supervised contract (read by py_workflows). Plain
    # (non-annotated) class attribute so @dataclass does not treat it as a field.
    is_supervised = True

    outcome: str
    threshold: float = 0.8
    n_bootstrap: int = 100
    sample_fraction: float = 0.5
    estimator: Optional[Any] = None
    n_features_per_bootstrap: Optional[int] = None
    cv_type: str = "timeseries"
    block_size: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    random_state: Optional[int] = None
    n_jobs: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _selection_frequencies: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if not (0 < self.threshold <= 1):
            raise ValueError(f"threshold must be in (0, 1], got {self.threshold}")
        if not (0 < self.sample_fraction <= 1):
            raise ValueError(f"sample_fraction must be in (0, 1], got {self.sample_fraction}")
        if self.n_bootstrap < 1:
            raise ValueError(f"n_bootstrap must be >= 1, got {self.n_bootstrap}")
        if self.cv_type not in ("timeseries", "blocked", "kfold"):
            raise ValueError(
                f"cv_type must be 'timeseries', 'blocked', or 'kfold', got '{self.cv_type}'"
            )
        if self.block_size is not None and self.block_size < 1:
            raise ValueError(f"block_size must be >= 1, got {self.block_size}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by performing stability selection."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to test
        if self.columns is None:
            test_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            test_cols = [self.columns]
        elif callable(self.columns):
            test_cols = self.columns(data)
        else:
            test_cols = self.columns

        if len(test_cols) == 0:
            warnings.warn("No columns for stability selection")
            prepared = replace(self)

            prepared._selected_features = []

            prepared._is_prepared = True

            return prepared

        X = data[test_cols].copy()
        X = X.select_dtypes(include=[np.number])

        # Handle missing values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X_clean = X[valid_idx]
        y_clean = y[valid_idx]

        if X_clean.shape[0] < 2:
            warnings.warn("Insufficient data for stability selection")
            prepared = replace(self)

            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Determine estimator
        if self.estimator is None:
            # Auto-detect regression vs classification
            if y_clean.dtype == "object" or len(y_clean.unique()) < 10:
                estimator = RandomForestClassifier(
                    n_estimators=50, max_depth=5, random_state=self.random_state, n_jobs=-1
                )
            else:
                estimator = RandomForestRegressor(
                    n_estimators=50, max_depth=5, random_state=self.random_state, n_jobs=-1
                )
        else:
            estimator = self.estimator

        # Determine number of features to select per bootstrap
        if self.n_features_per_bootstrap is None:
            n_select = max(1, len(test_cols) // 2)
        else:
            n_select = min(self.n_features_per_bootstrap, len(test_cols))

        # Perform bootstrap stability selection (parallel-capable)
        from joblib import Parallel, delayed

        from py_core.worker_threads import capped_worker_task

        rng = np.random.RandomState(self.random_state)
        seeds = rng.randint(0, 2**31, size=self.n_bootstrap)

        # Compute effective block_size once so the worker receives a plain int/None
        block_size_effective = (
            self.block_size
            if self.block_size
            else max(1, int(X_clean.shape[0] ** (1 / 3))) if self.cv_type != "kfold" else None
        )

        effective_n_jobs = self.n_jobs if self.n_jobs is not None else 1
        # Per-worker BLAS/OpenMP caps, also under LOKY_START_METHOD=spawn.
        run_one = capped_worker_task(_run_one_bootstrap, effective_n_jobs)

        results = Parallel(n_jobs=effective_n_jobs)(
            delayed(run_one)(
                seed=int(seeds[i]),
                X_clean_values=X_clean.values,
                y_clean_values=y_clean.values,
                col_names=list(test_cols),
                sample_fraction=self.sample_fraction,
                n_select=n_select,
                estimator=estimator,
                cv_type=self.cv_type,
                block_size=block_size_effective,
            )
            for i in range(self.n_bootstrap)
        )

        # Aggregate counts across all *successful* bootstrap results.
        # STABSEL-1: a worker returns None when the estimator fit failed on that
        # resample. Such iterations must be excluded from the denominator so a
        # feature's stability frequency is not silently deflated by failures.
        successful_results = [r for r in results if r is not None]
        n_failed = len(results) - len(successful_results)
        if n_failed > 0:
            warnings.warn(
                f"Stability selection: {n_failed} of {self.n_bootstrap} bootstrap "
                "fits failed and were excluded from the selection-frequency "
                "denominator (computed over "
                f"{len(successful_results)} successful resamples).",
                stacklevel=2,
            )

        n_effective = len(successful_results)
        if n_effective == 0:
            # Every resample failed — cannot estimate stability. Fall back to
            # keeping all candidate features and flag it rather than reporting
            # spurious zero frequencies.
            warnings.warn(
                "Stability selection: all bootstrap fits failed; keeping all "
                "candidate features.",
                stacklevel=2,
            )
            prepared = replace(self)
            prepared._selected_features = list(X.columns)
            prepared._selection_frequencies = {col: float("nan") for col in test_cols}
            prepared._is_prepared = True
            return prepared

        selection_counts = {col: 0 for col in test_cols}
        for selected_names in successful_results:
            for name in selected_names:
                if name in selection_counts:
                    selection_counts[name] += 1

        # Calculate selection frequencies over successful resamples only.
        selection_frequencies = {
            col: count / n_effective for col, count in selection_counts.items()
        }

        # Select features with frequency >= threshold
        selected_features = [
            col for col, freq in selection_frequencies.items() if freq >= self.threshold
        ]

        if len(selected_features) == 0:
            warnings.warn(
                f"No features selected with threshold {self.threshold}. "
                f"Consider lowering threshold or increasing n_bootstrap."
            )
            selected_features = list(X.columns)

        prepared = replace(self)

        prepared._selected_features = selected_features

        prepared._selection_frequencies = selection_frequencies

        prepared._is_prepared = True

        return prepared

    def _get_bootstrap_indices(
        self, n_samples: int, sample_fraction: float, rng: np.random.RandomState
    ) -> np.ndarray:
        """
        Get bootstrap sample indices based on cv_type.

        For 'kfold': Standard random bootstrap with replacement
        For 'timeseries'/'blocked': Block bootstrap to preserve temporal structure
        """
        n_select = int(n_samples * sample_fraction)

        if self.cv_type == "kfold":
            # Standard bootstrap with replacement (for non-time-series data)
            return rng.choice(n_samples, size=n_select, replace=True)

        else:
            # Block bootstrap for time series data
            # Use optimal block size n^(1/3) if not specified
            block_size = self.block_size if self.block_size else max(1, int(n_samples ** (1 / 3)))

            # Number of blocks needed
            n_blocks = (n_select + block_size - 1) // block_size

            # Sample block starting positions
            max_start = max(1, n_samples - block_size + 1)
            block_starts = rng.choice(max_start, size=n_blocks, replace=True)

            # Build sample indices from blocks
            indices = []
            for start in block_starts:
                end = min(start + block_size, n_samples)
                indices.extend(range(start, end))
                if len(indices) >= n_select:
                    break

            # Trim to exact size and return as array
            return np.array(indices[:n_select])

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply stability-based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = self._selected_features.copy()
        if self.outcome in result.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        result = result[[c for c in cols_to_keep if c in result.columns]]

        return result


@dataclass
class StepSelectLofo:
    """
    Leave-One-Feature-Out (LOFO) importance for feature selection.

    Measures each feature's importance by comparing model performance with
    and without that feature. More robust than single feature importances
    as it captures interactions and dependencies between features.

    IMPORTANT: By default, uses time series cross-validation (cv_type='timeseries')
    to prevent temporal data leakage when working with time series data.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    threshold : float, optional
        Minimum importance to keep feature. If None, uses top_n or top_p
    top_n : int, optional
        Keep top N features by importance
    top_p : float, optional
        Keep top proportion of features (e.g., 0.2 for top 20%)
    estimator : estimator, optional
        Sklearn estimator for evaluation. If None, uses RandomForest
    cv_folds : int, default=5
        Number of cross-validation folds for evaluation
    cv_type : str, default='timeseries'
        Type of cross-validation:
        - 'timeseries': TimeSeriesSplit (default, prevents temporal leakage)
        - 'blocked': BlockedTimeSeriesSplit with gap between train/test
        - 'kfold': Standard KFold (use only for non-time-series data)
    cv_gap : int, default=0
        Gap between train and test sets for 'blocked' cv_type
    embargo : int, default=0
        Rows to drop at the training side of each fold boundary (purged CV).
        Eliminates label-overlap and serial bleed-through leakage. Set to
        max(label_horizon, 2 * tau_int) for time-series data.
    feature_groups : dict[str, list[str]], optional
        Group-level LOFO. Each group is dropped as a whole. Importance is
        split equally among group members. When None, per-feature LOFO is used.
    scoring : str, optional
        Scoring metric for sklearn. If None, uses default for estimator
    columns : selector, optional
        Which columns to test. If None, uses all numeric columns
    random_state : int, optional
        Random seed for reproducibility
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> # Default: uses time series CV to prevent data leakage
    >>> rec = recipe().step_select_lofo(outcome='target', top_n=10)
    >>>
    >>> # Use blocked CV with gap for stronger temporal separation
    >>> rec = recipe().step_select_lofo(
    ...     outcome='target', threshold=0.01, cv_type='blocked', cv_gap=5
    ... )
    >>>
    >>> # Use kfold for non-time-series data
    >>> rec = recipe().step_select_lofo(
    ...     outcome='target', top_n=10, cv_type='kfold'
    ... )
    >>>
    >>> # Purged CV: drop 5 rows at each fold boundary
    >>> rec = recipe().step_select_lofo(
    ...     outcome='target', top_n=5, embargo=5
    ... )
    >>>
    >>> # Group-level LOFO: drop correlated clusters together
    >>> rec = recipe().step_select_lofo(
    ...     outcome='target', top_n=3,
    ...     feature_groups={'macro': ['gdp', 'cpi'], 'tech': ['rsi', 'macd']}
    ... )

    Notes
    -----
    LOFO importance for feature i is:
        importance_i = score(all features) - score(all features except i)

    Features with positive importance improve model performance.

    When ``embargo > 0`` the standard CV splitter is replaced with a
    purged walk-forward loop that removes ``embargo`` rows from the training
    side of the fold boundary before scoring each LOFO subset, preventing
    label-overlap and autocorrelation bleed-through.

    When ``feature_groups`` is provided, each group is dropped as a unit and
    the resulting cluster-level importance is split equally among members.
    This avoids the masking bias that occurs when correlated features in
    the same group each appear marginally unimportant individually.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: Optional[float] = None
    top_n: Optional[int] = None
    top_p: Optional[float] = None
    estimator: Optional[Any] = None
    cv_folds: int = 5
    cv_type: str = "timeseries"
    cv_gap: int = 0
    embargo: int = 0
    # Time-series CV windowing (time_series_cv-style); see StepSelectShap.
    cv_initial: Optional[int] = None
    cv_assess: Optional[int] = None
    cv_skip: int = 0
    cv_slice_limit: Optional[int] = None
    cv_window: str = "expanding"
    feature_groups: Optional[Dict[str, List[str]]] = None
    scoring: Optional[str] = None
    columns: Union[None, str, List[str], Callable] = None
    random_state: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _importances: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        modes = sum([self.threshold is not None, self.top_n is not None, self.top_p is not None])
        if modes == 0:
            raise ValueError("Must specify one of: threshold, top_n, or top_p")
        if modes > 1:
            raise ValueError("Can only specify one of: threshold, top_n, or top_p")
        if self.top_p is not None and not (0 < self.top_p <= 1):
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.cv_folds < 1:
            raise ValueError(f"cv_folds must be >= 1, got {self.cv_folds}")
        if self.cv_type not in ("timeseries", "blocked", "kfold"):
            raise ValueError(
                f"cv_type must be 'timeseries', 'blocked', or 'kfold', got '{self.cv_type}'"
            )
        if self.embargo < 0:
            raise ValueError(f"embargo must be >= 0, got {self.embargo}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by calculating LOFO importances."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to test
        if self.columns is None:
            test_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            test_cols = [self.columns]
        elif callable(self.columns):
            test_cols = self.columns(data)
        else:
            test_cols = self.columns

        if len(test_cols) == 0:
            warnings.warn("No columns for LOFO importance")
            prepared = replace(self)

            prepared._selected_features = []

            prepared._is_prepared = True

            return prepared

        X = data[test_cols].copy()
        X = X.select_dtypes(include=[np.number])

        # Handle missing values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X_clean = X[valid_idx].values
        y_clean = y[valid_idx].values

        if X_clean.shape[0] < 2:
            warnings.warn("Insufficient data for LOFO importance")
            prepared = replace(self)

            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Determine estimator
        if self.estimator is None:
            if y.dtype == "object" or len(np.unique(y_clean)) < 10:
                estimator = RandomForestClassifier(
                    n_estimators=50, max_depth=5, random_state=self.random_state, n_jobs=-1
                )
            else:
                estimator = RandomForestRegressor(
                    n_estimators=50, max_depth=5, random_state=self.random_state, n_jobs=-1
                )
        else:
            estimator = self.estimator

        # Create CV splitter based on cv_type
        cv_splitter = self._create_cv_splitter(X_clean.shape[0])

        # Helper: compute mean CV score with optional embargo purging
        def _cv_score(X_mat: np.ndarray) -> float:
            """Mean cross-validated score, applying embargo purge when embargo > 0."""
            if self.embargo == 0:
                return cross_val_score(
                    clone(estimator),
                    X_mat,
                    y_clean,
                    cv=cv_splitter,
                    scoring=self.scoring,
                    n_jobs=-1,
                ).mean()

            # Purged walk-forward loop — manual fold iteration with embargo
            from sklearn.metrics import check_scoring

            scorer = check_scoring(clone(estimator), scoring=self.scoring)
            fold_scores = []
            for train_idx, test_idx in cv_splitter.split(X_mat):
                train_idx = np.asarray(train_idx)
                test_idx = np.asarray(test_idx)
                # Drop rows within embargo of the test boundary
                if len(test_idx) > 0:
                    cutoff = test_idx[0] - self.embargo
                    train_idx = train_idx[train_idx < cutoff]
                if len(train_idx) == 0:
                    continue  # skip fold if no training data after embargo
                est = clone(estimator)
                est.fit(X_mat[train_idx], y_clean[train_idx])
                fold_scores.append(scorer(est, X_mat[test_idx], y_clean[test_idx]))
            if len(fold_scores) == 0:
                raise ValueError(
                    "All folds were skipped after applying embargo. "
                    "Reduce embargo or increase data size."
                )
            return float(np.mean(fold_scores))

        # Baseline score with all features
        try:
            baseline_score = _cv_score(X_clean)
        except Exception as e:
            warnings.warn(f"Baseline evaluation failed: {e}. Keeping all features.")
            prepared = replace(self)

            prepared._selected_features = list(X.columns)
            prepared._importances = {}
            prepared._is_prepared = True
            return prepared

        # Helper: score without a set of column indices
        def _score_without_cols(col_indices):
            mask = np.ones(X_clean.shape[1], dtype=bool)
            for idx in col_indices:
                mask[idx] = False
            X_lofo = X_clean[:, mask]
            try:
                return _cv_score(X_lofo)
            except Exception:
                return baseline_score  # conservative: treat as no importance

        # Calculate LOFO importance — group-level or per-feature
        importances = {}
        if self.feature_groups is not None:
            # Group-level LOFO: drop entire cluster, measure cluster importance
            col_index = {col: i for i, col in enumerate(test_cols)}
            for group_name, group_cols in self.feature_groups.items():
                valid_group_cols = [c for c in group_cols if c in col_index]
                if not valid_group_cols:
                    continue
                drop_indices = [col_index[c] for c in valid_group_cols]
                group_importance = baseline_score - _score_without_cols(drop_indices)
                # Assign equal importance to all features in the group
                per_feature_importance = group_importance / len(valid_group_cols)
                for col in valid_group_cols:
                    importances[col] = per_feature_importance
            # Fill any test_cols not covered by any group with per-feature LOFO
            ungrouped = [col for col in test_cols if col not in importances]
            for col in ungrouped:
                col_idx = test_cols.index(col)
                importances[col] = baseline_score - _score_without_cols([col_idx])
        else:
            # Original per-feature LOFO
            for i, col in enumerate(test_cols):
                importances[col] = baseline_score - _score_without_cols([i])

        # Select features based on importance
        if self.threshold is not None:
            selected_features = [col for col, imp in importances.items() if imp >= self.threshold]
        elif self.top_n is not None:
            sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
            selected_features = [col for col, _ in sorted_features[: self.top_n]]
        else:  # top_p
            n_select = max(1, int(len(importances) * self.top_p))
            sorted_features = sorted(importances.items(), key=lambda x: x[1], reverse=True)
            selected_features = [col for col, _ in sorted_features[:n_select]]

        if len(selected_features) == 0:
            warnings.warn("No features selected by LOFO. Keeping all features.")
            selected_features = list(X.columns)

        prepared = replace(self)

        prepared._selected_features = selected_features

        prepared._importances = importances

        prepared._is_prepared = True

        return prepared

    def _create_cv_splitter(self, n_samples: int):
        """Create a CV splitter based on cv_type (time-series-safe by default;
        warns on shuffled kfold; honours cv_gap for timeseries and blocked)."""
        return resolve_cv_splitter(
            cv_type=self.cv_type,
            n_splits=self.cv_folds,
            gap=getattr(self, "cv_gap", 0),
            random_state=self.random_state,
            step_name="StepSelectLofo",
            initial=getattr(self, "cv_initial", None),
            assess=getattr(self, "cv_assess", None),
            skip=getattr(self, "cv_skip", 0),
            slice_limit=getattr(self, "cv_slice_limit", None),
            cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
        )

    def _create_blocked_cv(self):
        """Create a blocked time series CV splitter with gap."""
        return BlockedTimeSeriesSplit(n_splits=self.cv_folds, gap=self.cv_gap)

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply LOFO-based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = self._selected_features.copy()
        if self.outcome in result.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        result = result[[c for c in cols_to_keep if c in result.columns]]

        return result


@dataclass
class StepSelectGranger:
    """
    Select features using Granger causality test with bidirectional and instantaneous options.

    Tests if past values of each feature help predict the outcome, beyond what
    the outcome's own history provides. Features that Granger-cause the outcome
    (p-value < alpha) are selected.

    Parameters
    ----------
    outcome : str
        Name of outcome variable (must be time series)
    max_lag : int, default=5
        Maximum number of lags to test
    test : str, default='ssr_ftest'
        Test type: 'ssr_ftest', 'ssr_chi2test', 'lrtest', 'params_ftest'
    alpha : float, default=0.05
        Significance level for Granger causality test
    bidirectional : bool, default=False
        If True, also test if outcome Granger-causes features (feedback loops).
        Features with bidirectional causality are flagged.
    require_unidirectional : bool, default=False
        If True (and bidirectional=True), only select features that cause
        outcome but are NOT caused by outcome (pure predictors).
    test_instantaneous : bool, default=False
        If True, also test for instantaneous (contemporaneous) causality
        using correlation of VAR residuals.
    optimal_lag : bool, default=False
        If True, select optimal lag per feature using AIC/BIC instead of max_lag
    lag_criterion : str, default='aic'
        Criterion for optimal lag selection: 'aic' or 'bic'
    min_effect_size : float, optional
        Minimum F-statistic to consider (filters weak effects)
    columns : selector, optional
        Which columns to test. If None, uses all numeric columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : List[str]
        Features that Granger-cause the outcome
    _pvalues : Dict[str, float]
        Minimum p-value for each feature (forward direction)
    _reverse_pvalues : Dict[str, float]
        P-values for reverse causality (outcome -> feature)
    _instantaneous_pvalues : Dict[str, float]
        P-values for instantaneous causality
    _optimal_lags : Dict[str, int]
        Optimal lag for each feature (if optimal_lag=True)
    _f_statistics : Dict[str, float]
        F-statistics for each feature
    _causality_type : Dict[str, str]
        Type of causality: 'unidirectional', 'bidirectional', 'feedback', 'none'

    Examples
    --------
    >>> # Basic Granger causality
    >>> rec = recipe().step_select_granger(
    ...     outcome='sales', max_lag=5, alpha=0.05
    ... )

    >>> # Bidirectional test, only keep pure predictors
    >>> rec = recipe().step_select_granger(
    ...     outcome='price', max_lag=10,
    ...     bidirectional=True,
    ...     require_unidirectional=True
    ... )

    >>> # With instantaneous causality test
    >>> rec = recipe().step_select_granger(
    ...     outcome='returns',
    ...     test_instantaneous=True,
    ...     optimal_lag=True
    ... )

    Notes
    -----
    Granger causality tests if X helps predict Y beyond Y's own history.
    It does NOT imply true causality, only predictive precedence.

    Bidirectional causality indicates feedback loops, which may complicate
    interpretation. For stakeholder communication:
    - Unidirectional: "X predicts Y without feedback"
    - Bidirectional: "X and Y influence each other (feedback)"
    - Instantaneous: "X and Y move together contemporaneously"

    Data should be stationary for valid Granger causality tests.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    max_lag: int = 5
    test: str = "ssr_ftest"
    alpha: float = 0.05
    bidirectional: bool = False
    require_unidirectional: bool = False
    test_instantaneous: bool = False
    optimal_lag: bool = False
    lag_criterion: Literal["aic", "bic"] = "aic"
    min_effect_size: Optional[float] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _pvalues: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _reverse_pvalues: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _instantaneous_pvalues: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _optimal_lags: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _f_statistics: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _causality_type: Dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.max_lag < 1:
            raise ValueError(f"max_lag must be >= 1, got {self.max_lag}")
        if not (0 < self.alpha <= 1):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")
        valid_tests = ["ssr_ftest", "ssr_chi2test", "lrtest", "params_ftest"]
        if self.test not in valid_tests:
            raise ValueError(f"test must be one of {valid_tests}, got {self.test}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by running Granger causality tests."""
        if self.skip or not training:
            return self

        from statsmodels.tsa.stattools import grangercausalitytests

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to test
        if self.columns is None:
            test_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            test_cols = [self.columns]
        elif callable(self.columns):
            test_cols = self.columns(data)
        else:
            test_cols = list(self.columns)

        if len(test_cols) == 0:
            warnings.warn("No columns for Granger causality test")
            prepared = replace(self)
            prepared._selected_features = []
            prepared._is_prepared = True
            return prepared

        X = data[test_cols].copy()
        X = X.select_dtypes(include=[np.number])

        # Test each feature
        pvalues = {}
        reverse_pvalues = {}
        instantaneous_pvalues = {}
        f_statistics = {}
        optimal_lags = {}
        causality_type = {}
        selected_features = []

        for col in X.columns:
            # Create test data [outcome, feature]
            test_data = pd.DataFrame({self.outcome: y, col: X[col]}).dropna()

            if len(test_data) < 2 * self.max_lag + 1:
                warnings.warn(f"Insufficient data for Granger test on {col}")
                pvalues[col] = 1.0
                causality_type[col] = "insufficient_data"
                continue

            try:
                # Run forward Granger causality test (feature -> outcome)
                result = grangercausalitytests(
                    test_data, **_granger_call_kwargs(grangercausalitytests, maxlag=self.max_lag)
                )

                # Find optimal lag or get minimum p-value across all lags
                min_pvalue = 1.0
                best_lag = 1
                max_fstat = 0.0

                for lag in range(1, self.max_lag + 1):
                    pval = result[lag][0][self.test][1]
                    fstat = result[lag][0][self.test][0]

                    if pval < min_pvalue:
                        min_pvalue = pval
                        best_lag = lag

                    if fstat > max_fstat:
                        max_fstat = fstat

                pvalues[col] = min_pvalue
                f_statistics[col] = max_fstat
                optimal_lags[col] = best_lag

                # Apply min_effect_size filter
                if self.min_effect_size is not None and max_fstat < self.min_effect_size:
                    causality_type[col] = "weak_effect"
                    continue

                # Check if forward causality is significant
                forward_significant = min_pvalue < self.alpha

                # Bidirectional test (outcome -> feature)
                reverse_significant = False
                if self.bidirectional:
                    # Reverse the column order for reverse test
                    reverse_data = test_data[[col, self.outcome]]
                    try:
                        reverse_result = grangercausalitytests(
                            reverse_data,
                            **_granger_call_kwargs(grangercausalitytests, maxlag=self.max_lag),
                        )

                        min_reverse_pvalue = 1.0
                        for lag in range(1, self.max_lag + 1):
                            pval = reverse_result[lag][0][self.test][1]
                            if pval < min_reverse_pvalue:
                                min_reverse_pvalue = pval

                        reverse_pvalues[col] = min_reverse_pvalue
                        reverse_significant = min_reverse_pvalue < self.alpha

                    except Exception:
                        reverse_pvalues[col] = 1.0

                # Instantaneous causality test
                instantaneous_significant = False
                if self.test_instantaneous:
                    try:
                        inst_pvalue = self._test_instantaneous_causality(test_data, col)
                        instantaneous_pvalues[col] = inst_pvalue
                        instantaneous_significant = inst_pvalue < self.alpha
                    except Exception:
                        instantaneous_pvalues[col] = 1.0

                # Determine causality type
                if forward_significant and reverse_significant:
                    causality_type[col] = "bidirectional"
                elif forward_significant:
                    causality_type[col] = "unidirectional"
                elif reverse_significant:
                    causality_type[col] = "reverse_only"
                elif instantaneous_significant:
                    causality_type[col] = "instantaneous_only"
                else:
                    causality_type[col] = "none"

                # Select feature based on criteria
                if forward_significant:
                    if self.require_unidirectional and reverse_significant:
                        # Skip bidirectional features when require_unidirectional
                        continue
                    selected_features.append(col)
                elif instantaneous_significant and self.test_instantaneous:
                    # Include features with only instantaneous causality
                    selected_features.append(col)

            except Exception as e:
                warnings.warn(f"Granger test failed for {col}: {e}")
                pvalues[col] = 1.0
                causality_type[col] = "error"

        if len(selected_features) == 0:
            warnings.warn(f"No features Granger-cause {self.outcome}. Keeping all.")
            selected_features = list(X.columns)

        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._pvalues = pvalues
        prepared._reverse_pvalues = reverse_pvalues
        prepared._instantaneous_pvalues = instantaneous_pvalues
        prepared._optimal_lags = optimal_lags
        prepared._f_statistics = f_statistics
        prepared._causality_type = causality_type
        prepared._is_prepared = True
        return prepared

    def _test_instantaneous_causality(self, data: pd.DataFrame, feature: str) -> float:
        """
        Test for instantaneous (contemporaneous) causality using VAR residuals.

        Fits a VAR model and tests if residuals are correlated.
        """
        from statsmodels.tsa.api import VAR
        from scipy.stats import pearsonr

        try:
            # Fit VAR model
            model = VAR(data)
            lag_order = min(self.max_lag, len(data) // 10)
            if lag_order < 1:
                lag_order = 1

            results = model.fit(lag_order)

            # Get residuals
            resids = results.resid

            # Test correlation of residuals
            if len(resids) > 2:
                corr, pvalue = pearsonr(resids.iloc[:, 0], resids.iloc[:, 1])
                return pvalue
            else:
                return 1.0

        except Exception:
            return 1.0

    def explain(self) -> Dict[str, Any]:
        """Generate stakeholder-friendly explanation of Granger causality results."""
        if not self._is_prepared:
            return {"error": "Step not yet prepared"}

        explanations = {
            "selected": self._selected_features,
            "causality_types": {},
            "rationale": {},
            "summary": {},
        }

        for feat in self._selected_features:
            ctype = self._causality_type.get(feat, "unknown")
            pval = self._pvalues.get(feat, 1.0)
            fstat = self._f_statistics.get(feat, 0.0)
            opt_lag = self._optimal_lags.get(feat, self.max_lag)

            explanations["causality_types"][feat] = ctype

            if ctype == "unidirectional":
                explanations["rationale"][feat] = (
                    f"Unidirectional Granger causality: {feat} predicts {self.outcome} "
                    f"(p={pval:.4f}, F={fstat:.2f}, optimal lag={opt_lag}). "
                    f"No reverse feedback detected."
                )
            elif ctype == "bidirectional":
                rev_pval = self._reverse_pvalues.get(feat, 1.0)
                explanations["rationale"][feat] = (
                    f"Bidirectional causality: {feat} and {self.outcome} influence each other "
                    f"(forward p={pval:.4f}, reverse p={rev_pval:.4f}). "
                    f"Indicates feedback relationship."
                )
            elif ctype == "instantaneous_only":
                inst_pval = self._instantaneous_pvalues.get(feat, 1.0)
                explanations["rationale"][feat] = (
                    f"Instantaneous causality only: {feat} and {self.outcome} move together "
                    f"contemporaneously (p={inst_pval:.4f}). No lagged predictive power."
                )

        # Summary statistics
        type_counts = {}
        for ctype in self._causality_type.values():
            type_counts[ctype] = type_counts.get(ctype, 0) + 1

        explanations["summary"] = {
            "total_tested": len(self._pvalues),
            "total_selected": len(self._selected_features),
            "causality_breakdown": type_counts,
        }

        return explanations

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply Granger-based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = self._selected_features.copy()
        if self.outcome in result.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        result = result[[c for c in cols_to_keep if c in result.columns]]

        return result


@dataclass
class StepSelectStepwise:
    """
    Stepwise feature selection based on AIC/BIC.

    Performs forward, backward, or bidirectional stepwise selection by
    iteratively adding/removing features based on information criteria (AIC/BIC).

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    direction : {'forward', 'backward', 'both'}, default='both'
        Direction of stepwise selection
    criterion : {'aic', 'bic'}, default='aic'
        Information criterion for model comparison
    max_steps : int, optional
        Maximum number of steps. If None, continues until no improvement
    model_type : {'auto', 'linear', 'logistic'}, default='auto'
        Type of model to fit
    columns : selector, optional
        Which columns to consider. If None, uses all numeric columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> rec = recipe().step_select_stepwise(
    ...     outcome='target', direction='forward', criterion='aic'
    ... )
    >>> rec = recipe().step_select_stepwise(
    ...     outcome='target', direction='both', criterion='bic'
    ... )

    Notes
    -----
    Stepwise selection can be unstable and may overfit. Consider using
    stability selection or cross-validation instead for more robust results.

    AIC = 2k - 2ln(L) where k is number of parameters, L is likelihood
    BIC = k*ln(n) - 2ln(L) where n is sample size
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    direction: Literal["forward", "backward", "both"] = "both"
    criterion: Literal["aic", "bic"] = "aic"
    max_steps: Optional[int] = None
    model_type: Literal["auto", "linear", "logistic"] = "auto"
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _final_criterion: float = field(default=float("inf"), init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by performing stepwise selection."""
        if self.skip or not training:
            return self

        import statsmodels.api as sm

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to consider
        if self.columns is None:
            candidate_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            candidate_cols = [self.columns]
        elif callable(self.columns):
            candidate_cols = self.columns(data)
        else:
            candidate_cols = self.columns

        if len(candidate_cols) == 0:
            warnings.warn("No columns for stepwise selection")
            prepared = replace(self)

            prepared._selected_features = []

            prepared._is_prepared = True

            return prepared

        X = data[candidate_cols].copy()
        X = X.select_dtypes(include=[np.number])

        # Handle missing values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X_clean = X[valid_idx]
        y_clean = y[valid_idx]

        if X_clean.shape[0] < 2:
            warnings.warn("Insufficient data for stepwise selection")
            prepared = replace(self)

            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Determine model type
        if self.model_type == "auto":
            if y_clean.dtype == "object" or len(y_clean.unique()) < 10:
                model_type = "logistic"
            else:
                model_type = "linear"
        else:
            model_type = self.model_type

        def get_criterion(features):
            """Fit model with given features and return AIC/BIC."""
            if len(features) == 0:
                return float("inf")

            X_subset = sm.add_constant(X_clean[features])

            try:
                if model_type == "logistic":
                    model = sm.Logit(y_clean, X_subset)
                else:
                    model = sm.OLS(y_clean, X_subset)

                result = model.fit(disp=False)
                return result.bic if self.criterion == "bic" else result.aic
            except Exception:
                return float("inf")

        # Perform stepwise selection
        if self.direction == "forward":
            selected = self._forward_selection(candidate_cols, get_criterion)
        elif self.direction == "backward":
            selected = self._backward_elimination(candidate_cols, get_criterion)
        else:  # both
            selected = self._bidirectional_selection(candidate_cols, get_criterion)

        if len(selected) == 0:
            warnings.warn("No features selected by stepwise. Keeping all.")
            selected = list(X.columns)

        prepared = replace(self)

        prepared._selected_features = selected
        prepared._final_criterion = get_criterion(selected)
        prepared._is_prepared = True
        return prepared

    def _forward_selection(self, candidates, get_criterion):
        """Forward stepwise selection."""
        selected = []
        remaining = list(candidates)
        current_criterion = float("inf")

        steps = 0
        while remaining and (self.max_steps is None or steps < self.max_steps):
            best_feature = None
            best_criterion = current_criterion

            for feature in remaining:
                test_features = selected + [feature]
                criterion = get_criterion(test_features)

                if criterion < best_criterion:
                    best_criterion = criterion
                    best_feature = feature

            if best_feature is None:
                break

            selected.append(best_feature)
            remaining.remove(best_feature)
            current_criterion = best_criterion
            steps += 1

        return selected

    def _backward_elimination(self, candidates, get_criterion):
        """Backward stepwise elimination."""
        selected = list(candidates)
        current_criterion = get_criterion(selected)

        steps = 0
        while len(selected) > 0 and (self.max_steps is None or steps < self.max_steps):
            worst_feature = None
            best_criterion = current_criterion

            for feature in selected:
                test_features = [f for f in selected if f != feature]
                criterion = get_criterion(test_features)

                if criterion < best_criterion:
                    best_criterion = criterion
                    worst_feature = feature

            if worst_feature is None:
                break

            selected.remove(worst_feature)
            current_criterion = best_criterion
            steps += 1

        return selected

    def _bidirectional_selection(self, candidates, get_criterion):
        """Bidirectional stepwise selection."""
        selected = []
        remaining = list(candidates)
        current_criterion = float("inf")

        steps = 0
        while self.max_steps is None or steps < self.max_steps:
            # Try adding a feature
            best_add = None
            best_add_criterion = current_criterion

            for feature in remaining:
                test_features = selected + [feature]
                criterion = get_criterion(test_features)

                if criterion < best_add_criterion:
                    best_add_criterion = criterion
                    best_add = feature

            # Try removing a feature
            best_remove = None
            best_remove_criterion = current_criterion

            for feature in selected:
                test_features = [f for f in selected if f != feature]
                criterion = get_criterion(test_features)

                if criterion < best_remove_criterion:
                    best_remove_criterion = criterion
                    best_remove = feature

            # Choose best action
            if best_add_criterion < best_remove_criterion:
                if best_add is not None:
                    selected.append(best_add)
                    remaining.remove(best_add)
                    current_criterion = best_add_criterion
                    steps += 1
                else:
                    break
            elif best_remove is not None:
                selected.remove(best_remove)
                remaining.append(best_remove)
                current_criterion = best_remove_criterion
                steps += 1
            else:
                break

        return selected

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply stepwise-based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = self._selected_features.copy()
        if self.outcome in result.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        result = result[[c for c in cols_to_keep if c in result.columns]]

        return result


@dataclass
class StepSelectProbe:
    """
    Probe feature selection using random features.

    Creates random "probe" features and compares real feature importances to
    probe importances. Selects only real features with importance greater than
    the maximum probe importance. This ensures selected features are better
    than random.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    n_probes : int, default=10
        Number of random probe features to create
    estimator : estimator, optional
        Sklearn estimator with feature_importances_ or coef_ attribute.
        If None, uses RandomForest
    threshold_percentile : float, default=100
        Percentile of probe importances to use as threshold (0-100).
        100 = maximum probe importance, 95 = 95th percentile, etc.
    columns : selector, optional
        Which columns to test. If None, uses all numeric columns
    random_state : int, optional
        Random seed for reproducibility
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> rec = recipe().step_select_probe(
    ...     outcome='target', n_probes=10
    ... )
    >>> rec = recipe().step_select_probe(
    ...     outcome='target', n_probes=20, threshold_percentile=95
    ... )

    Notes
    -----
    Probe features are random permutations of existing features or random noise.
    Real features must have importance exceeding the threshold to be selected.

    This method provides a data-driven threshold rather than arbitrary cutoffs.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    n_probes: int = 10
    estimator: Optional[Any] = None
    threshold_percentile: float = 100
    columns: Union[None, str, List[str], Callable] = None
    random_state: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _importances: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _probe_threshold: float = field(default=0.0, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.n_probes < 1:
            raise ValueError(f"n_probes must be >= 1, got {self.n_probes}")
        if not (0 <= self.threshold_percentile <= 100):
            raise ValueError(
                f"threshold_percentile must be in [0, 100], got {self.threshold_percentile}"
            )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare the step by creating probes and selecting features."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns to test
        if self.columns is None:
            test_cols = [
                c for c in data.select_dtypes(include=[np.number]).columns if c != self.outcome
            ]
        elif isinstance(self.columns, str):
            test_cols = [self.columns]
        elif callable(self.columns):
            test_cols = self.columns(data)
        else:
            test_cols = self.columns

        if len(test_cols) == 0:
            warnings.warn("No columns for probe selection")
            prepared = replace(self)

            prepared._selected_features = []

            prepared._is_prepared = True

            return prepared

        X = data[test_cols].copy()
        X = X.select_dtypes(include=[np.number])

        # Handle missing values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X_clean = X[valid_idx]
        y_clean = y[valid_idx]

        if X_clean.shape[0] < 2:
            warnings.warn("Insufficient data for probe selection")
            prepared = replace(self)

            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Create probe features (random permutations) using local RNG
        rng = np.random.default_rng(self.random_state)
        probe_features = {}

        for i in range(self.n_probes):
            # Randomly select a real feature to permute
            base_feature = rng.choice(X_clean.columns)
            probe_name = f"__probe_{i}__"
            # Permute values to destroy relationship with outcome
            probe_features[probe_name] = rng.permutation(X_clean[base_feature].values)

        # Combine real features with probes
        X_with_probes = X_clean.copy()
        for name, values in probe_features.items():
            X_with_probes[name] = values

        # Determine estimator
        if self.estimator is None:
            if y_clean.dtype == "object" or len(y_clean.unique()) < 10:
                estimator = RandomForestClassifier(
                    n_estimators=100, max_depth=5, random_state=self.random_state, n_jobs=-1
                )
            else:
                estimator = RandomForestRegressor(
                    n_estimators=100, max_depth=5, random_state=self.random_state, n_jobs=-1
                )
        else:
            estimator = self.estimator

        # Fit model
        try:
            estimator.fit(X_with_probes, y_clean)

            # Get feature importances
            if hasattr(estimator, "feature_importances_"):
                importances_array = estimator.feature_importances_
            elif hasattr(estimator, "coef_"):
                importances_array = np.abs(estimator.coef_).flatten()
            else:
                warnings.warn("Estimator has no feature_importances_ or coef_")
                prepared = replace(self)
                prepared._selected_features = list(X.columns)
                prepared._is_prepared = True
                return prepared

            # Map importances to feature names
            all_features = list(X_with_probes.columns)
            importances_dict = dict(zip(all_features, importances_array))

            # Separate real and probe importances
            real_importances = {
                k: v for k, v in importances_dict.items() if not k.startswith("__probe_")
            }
            probe_importances = [v for k, v in importances_dict.items() if k.startswith("__probe_")]

            # Calculate threshold from probes
            if len(probe_importances) > 0:
                threshold = np.percentile(probe_importances, self.threshold_percentile)
            else:
                threshold = 0.0

            # Select features with importance > threshold
            selected_features = [col for col, imp in real_importances.items() if imp > threshold]

            if len(selected_features) == 0:
                warnings.warn(f"No features exceed probe threshold {threshold:.4f}. Keeping all.")
                selected_features = list(X.columns)

            prepared = replace(self)

            prepared._selected_features = selected_features

            prepared._importances = real_importances

            prepared._probe_threshold = threshold

            prepared._is_prepared = True

            return prepared

        except Exception as e:
            warnings.warn(f"Probe selection failed: {e}. Keeping all features.")
            prepared = replace(self)

            prepared._selected_features = list(X.columns)
            prepared._importances = {}
            prepared._probe_threshold = 0.0
            prepared._is_prepared = True
            return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply probe-based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = self._selected_features.copy()
        if self.outcome in result.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        result = result[[c for c in cols_to_keep if c in result.columns]]

        return result
