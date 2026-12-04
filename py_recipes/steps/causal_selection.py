"""
Causal feature selection preprocessing steps

Provides causality-based feature selection methods for time series and general data.
"""

import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional
import pandas as pd
import numpy as np


@contextmanager
def _tigramite_numpy2_corrcoef():
    """Let tigramite call ``np.corrcoef(..., ddof=0)`` on NumPy 2.

    NumPy 1 accepted ``ddof`` and ``bias`` on ``corrcoef`` and ignored them.
    NumPy 2 removed both. tigramite 5.2 still passes ``ddof=0`` from
    ``_get_acf`` (CMIknn block length) and from ``data_processing``.
    The patch is active only around the PCMCI call and is a no-op on NumPy 1.
    """
    if int(np.__version__.split(".", 1)[0]) < 2:
        yield
        return

    original = np.corrcoef

    def corrcoef(x, y=None, rowvar=True, bias=None, ddof=None, *, dtype=None):
        del bias, ddof
        if dtype is None:
            return original(x, y, rowvar=rowvar)
        return original(x, y, rowvar=rowvar, dtype=dtype)

    np.corrcoef = corrcoef
    try:
        yield
    finally:
        np.corrcoef = original


def check_stationarity(
    data: pd.DataFrame, columns: List[str], alpha: float = 0.05, min_samples: int = 20
) -> List[str]:
    """
    Check stationarity of time series columns using ADF and KPSS tests.

    A series is considered non-stationary if:
    - ADF test fails to reject null (p > alpha): evidence of unit root
    - KPSS test rejects null (p < alpha): evidence against stationarity

    Parameters
    ----------
    data : pd.DataFrame
        Data containing time series columns
    columns : List[str]
        Column names to test
    alpha : float, default=0.05
        Significance level for tests
    min_samples : int, default=20
        Minimum samples required for valid test

    Returns
    -------
    non_stationary : List[str]
        List of column names that appear non-stationary
    """
    try:
        from statsmodels.tsa.stattools import adfuller, kpss
    except ImportError:
        warnings.warn(
            "statsmodels required for stationarity tests. " "Install with: pip install statsmodels",
            ImportWarning,
        )
        return []

    non_stationary = []

    for col in columns:
        if col not in data.columns:
            continue

        series = data[col].dropna()

        if len(series) < min_samples:
            continue

        try:
            # ADF test (null: unit root / non-stationary)
            adf_result = adfuller(series, autolag="AIC")
            adf_pvalue = adf_result[1]

            # KPSS test (null: stationary)
            # Use regression='c' for level stationarity
            try:
                kpss_result = kpss(series, regression="c", nlags="auto")
                kpss_pvalue = kpss_result[1]
            except Exception as e:
                warnings.warn(f"KPSS test failed for column '{col}': {e}")
                kpss_pvalue = 1.0

            # Non-stationary if ADF fails to reject AND KPSS rejects
            # This is conservative - both tests must agree on non-stationarity
            if adf_pvalue > alpha and kpss_pvalue < alpha:
                non_stationary.append(col)

        except Exception as e:
            warnings.warn(f"Stationarity check failed for column '{col}': {e}")
            continue

    return non_stationary


@dataclass
class StepSelectPCMCI:
    """
    Select features using PC algorithm with Momentary Conditional Independence (PCMCI).

    PCMCI is a causal discovery algorithm specifically designed for time series data.
    It identifies causal relationships by testing conditional independence while
    accounting for temporal structure and confounders.

    Best for: Multivariate time series with potential confounding
    Complexity: O(N * tau_max^2 * p^2) where N=samples, p=features
    Assumptions: Stationarity, causal sufficiency, faithfulness

    Parameters
    ----------
    outcome : str
        Target variable name
    tau_max : int, default=3
        Maximum time lag to consider
    pc_alpha : float, default=0.05
        Significance level for conditional independence tests
    top_n : int, default=10
        Number of top causal parents to select (used when return_all_significant=False)
    method : str, default='parcorr'
        Conditional independence test method:
        - 'parcorr': Partial correlation (fast, assumes linearity)
        - 'gpdc': Gaussian process distance correlation (non-linear)
        - 'cmi_knn': Conditional mutual info via k-NN (non-linear)
    algorithm : str, default='pcmci'
        PCMCI algorithm variant:
        - 'pcmci': Standard PCMCI algorithm
        - 'pcmci+': PCMCI+ variant (faster for large datasets with many variables)
    return_all_significant : bool, default=False
        If True, returns ALL features with significant causal links to outcome,
        ignoring top_n. If False, returns only top_n by strength.
    min_effect_size : float, optional
        Minimum absolute effect size (correlation/MI) to consider.
        Helps filter out statistically significant but weak effects.
    include_contemporaneous : bool, default=True
        Include contemporaneous (lag=0) causal effects
    check_stationarity : bool, default=True
        Whether to check stationarity before running PCMCI
    stationarity_alpha : float, default=0.05
        Significance level for stationarity tests
    verbosity : int, default=0
        Verbosity level (0=silent, 1=basic, 2=detailed)
    skip : bool, default=False
        Skip this step during prep/bake
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : List[str]
        Features selected as causal parents
    _causal_links : Dict[str, Dict]
        Detailed causal link info per feature (lag, strength, p-value)
    _effect_sizes : Dict[str, float]
        Maximum effect size per feature across all lags

    Examples
    --------
    >>> # Select top 10 causal parents with standard PCMCI
    >>> recipe().step_select_pcmci(outcome='y', tau_max=5, pc_alpha=0.01, top_n=10)

    >>> # Use PCMCI+ for faster performance
    >>> recipe().step_select_pcmci(
    ...     outcome='y', tau_max=5, pc_alpha=0.01, top_n=10, algorithm='pcmci+'
    ... )

    >>> # Return ALL significant causal parents
    >>> recipe().step_select_pcmci(
    ...     outcome='y', tau_max=5, pc_alpha=0.01,
    ...     return_all_significant=True, min_effect_size=0.1
    ... )

    Notes
    -----
    PCMCI discovers causal parents by:
    1. PC algorithm: Removes spurious links via conditional independence tests
    2. MCI: Momentary conditional independence tests for remaining links

    PCMCI assumes stationarity. If check_stationarity=True (default), a warning
    will be issued if any variables appear non-stationary. Consider applying
    step_diff() or step_detrend() before causal discovery for non-stationary data.

    For stakeholder communication:
    - |effect| > 0.5: Strong causal effect
    - |effect| > 0.3: Moderate causal effect
    - |effect| > 0.1: Weak causal effect
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    tau_max: int = 3
    pc_alpha: float = 0.05
    top_n: int = 10
    method: str = "parcorr"
    algorithm: str = "pcmci"
    return_all_significant: bool = False
    min_effect_size: Optional[float] = None
    include_contemporaneous: bool = True
    check_stationarity: bool = True
    stationarity_alpha: float = 0.05
    verbosity: int = 0
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectPCMCI":
        """
        Identify causal parents using PCMCI algorithm.

        Args:
            data: Training data (should be time-indexed or have sequential rows)
            training: Whether this is training data

        Returns:
            PreparedStepSelectPCMCI with selected causal features
        """
        try:
            from tigramite.pcmci import PCMCI
            from tigramite import data_processing as pp
        except ImportError:
            raise ImportError(
                "tigramite is required for step_select_pcmci. "
                "Install it with: pip install tigramite"
            )

        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectPCMCI(
                selected_features=[],
                causal_graph=None,
                p_values=None,
                val_matrix=None,
                outcome=self.outcome,
            )

        # Prepare data in format expected by tigramite (time x variables)
        # Order: [outcome, predictor1, predictor2, ...]
        var_names = [self.outcome] + predictor_cols

        # tigramite's construct_array() (called internally by both
        # run_pcmci and run_pcmciplus, always with the default
        # cut_off='2xtau_max') discards the first 2*tau_max rows as lag
        # burn-in before selecting valid reference points. When n_samples
        # <= 2*tau_max, zero reference points survive, samples_datasets
        # stays empty, and tigramite's own
        # np.concatenate(tuple(samples_datasets.values()), axis=1) raises an
        # opaque "need at least one array to concatenate" ValueError deep in
        # tigramite/data_processing.py. Validate up front so the failure is
        # attributable and actionable instead.
        n_samples = len(data)
        min_samples_required = 2 * self.tau_max + 1
        if n_samples < min_samples_required:
            raise ValueError(
                f"step_select_pcmci: tau_max={self.tau_max} requires at least "
                f"{min_samples_required} rows of data (tigramite discards the "
                f"first 2*tau_max={2 * self.tau_max} rows as lag burn-in), but "
                f"only {n_samples} row(s) were provided. Reduce tau_max or "
                f"provide more data."
            )

        # Check stationarity if enabled
        if self.check_stationarity:
            non_stationary = check_stationarity(
                data=data, columns=var_names, alpha=self.stationarity_alpha
            )
            if non_stationary:
                warnings.warn(
                    f"PCMCI assumes stationarity, but the following variables appear "
                    f"non-stationary based on ADF/KPSS tests: {non_stationary}. "
                    f"Consider applying step_diff() or step_detrend() before causal "
                    f"discovery. Results may be unreliable for non-stationary data. "
                    f"Set check_stationarity=False to suppress this warning.",
                    UserWarning,
                    stacklevel=2,
                )

        data_matrix = data[var_names].values

        # Select conditional independence test
        if self.method == "parcorr":
            from tigramite.independence_tests.parcorr import ParCorr

            cond_ind_test = ParCorr()
        elif self.method == "gpdc":
            try:
                from tigramite.independence_tests.gpdc import GPDC

                cond_ind_test = GPDC()
            except ImportError:
                raise ImportError(
                    "GPDC method requires dcor package. "
                    "Install it with: pip install dcor\n"
                    "Or use method='parcorr' instead."
                )
        elif self.method == "cmi_knn":
            try:
                from tigramite.independence_tests.cmiknn import CMIknn

                cond_ind_test = CMIknn()
            except ImportError:
                raise ImportError(
                    "CMI-kNN method requires sklearn. " "Use method='parcorr' instead."
                )
        else:
            raise ValueError(
                f"Unknown method '{self.method}'. " f"Choose from: 'parcorr', 'gpdc', 'cmi_knn'"
            )

        # tigramite 5.2 passes ddof= to np.corrcoef. NumPy 2 rejects it.
        with _tigramite_numpy2_corrcoef():
            dataframe = pp.DataFrame(data_matrix, var_names=var_names, missing_flag=None)
            pcmci = PCMCI(
                dataframe=dataframe, cond_ind_test=cond_ind_test, verbosity=self.verbosity
            )
            if self.algorithm == "pcmci+":
                results = pcmci.run_pcmciplus(tau_max=self.tau_max, pc_alpha=self.pc_alpha)
            elif self.algorithm == "pcmci":
                results = pcmci.run_pcmci(tau_max=self.tau_max, pc_alpha=self.pc_alpha)
            else:
                raise ValueError(
                    f"Unknown algorithm '{self.algorithm}'. " f"Choose from: 'pcmci', 'pcmci+'"
                )

        # Extract causal graph and p-values
        # Shape: (n_vars, n_vars, tau_max+1)
        # tigramite convention: graph[i, j, tau] == "-->" means
        # variable i at lag tau is a parent of variable j at lag 0
        causal_graph = results["graph"]
        p_matrix = results["p_matrix"]
        val_matrix = results["val_matrix"]  # Test statistic values

        # Find parents of outcome variable (index 0)
        # A parent is any variable j where causal_graph[j, 0, tau] == "-->" for any tau
        parent_scores = {}
        parent_p_values = {}
        causal_links = {}  # Detailed link info

        # Determine starting tau based on include_contemporaneous
        start_tau = 0 if self.include_contemporaneous else 1

        for j in range(1, len(var_names)):  # Skip outcome itself (index 0)
            var_name = var_names[j]

            # Check all lags
            max_val = 0.0
            min_p = 1.0
            has_edge = False
            links = []

            for tau in range(start_tau, self.tau_max + 1):
                if causal_graph[j, 0, tau] != "":
                    has_edge = True
                    # Use absolute correlation value as strength
                    val = abs(val_matrix[j, 0, tau]) if not np.isnan(val_matrix[j, 0, tau]) else 0.0
                    p_val = p_matrix[j, 0, tau]

                    links.append(
                        {
                            "lag": tau,
                            "effect_size": val,
                            "p_value": p_val,
                            "link_type": causal_graph[j, 0, tau],
                        }
                    )

                    if val > max_val:
                        max_val = val
                    if p_val < min_p:
                        min_p = p_val

            if has_edge:
                # Apply min_effect_size filter if specified
                if self.min_effect_size is not None and max_val < self.min_effect_size:
                    continue

                parent_scores[var_name] = max_val
                parent_p_values[var_name] = min_p
                causal_links[var_name] = {
                    "max_effect_size": max_val,
                    "min_p_value": min_p,
                    "links": links,
                }

        # Select features based on return_all_significant or top_n
        if self.return_all_significant:
            # Return ALL features with significant causal links
            selected_features = list(parent_scores.keys())
        else:
            # Select top N features by correlation strength
            if len(parent_scores) > 0:
                sorted_parents = sorted(parent_scores.items(), key=lambda x: x[1], reverse=True)
                selected_features = [name for name, _ in sorted_parents[: self.top_n]]
            else:
                selected_features = []

        return PreparedStepSelectPCMCI(
            selected_features=selected_features,
            causal_graph=causal_graph,
            p_values=parent_p_values,
            val_matrix=val_matrix,
            outcome=self.outcome,
            causal_links=causal_links,
            effect_sizes=parent_scores,
        )


@dataclass
class PreparedStepSelectPCMCI:
    """
    Fitted PCMCI feature selection step.

    Attributes
    ----------
    selected_features : List[str]
        List of selected causal parent features
    causal_graph : np.ndarray, optional
        Full causal graph from PCMCI (n_vars x n_vars x tau_max+1)
    p_values : dict, optional
        Dictionary of minimum p-values for selected features
    val_matrix : np.ndarray, optional
        Matrix of test statistic values
    outcome : str
        Name of outcome variable (preserved in bake)
    causal_links : dict, optional
        Detailed causal link info per feature (lag, strength, p-value)
    effect_sizes : dict, optional
        Maximum effect size per feature across all lags
    """

    selected_features: List[str]
    causal_graph: Optional[np.ndarray]
    p_values: Optional[dict]
    val_matrix: Optional[np.ndarray]
    outcome: str
    causal_links: Optional[dict] = None
    effect_sizes: Optional[dict] = None

    def explain(self) -> dict:
        """
        Generate stakeholder-friendly explanation of causal feature selection.

        Returns
        -------
        dict
            Dictionary containing selected features, rationale, and effect sizes
        """

        def interpret_strength(effect: float) -> str:
            if effect >= 0.5:
                return "strong"
            elif effect >= 0.3:
                return "moderate"
            elif effect >= 0.1:
                return "weak"
            else:
                return "very weak"

        explanations = {
            "selected": self.selected_features,
            "rationale": {},
            "effect_sizes": self.effect_sizes or {},
            "causal_links": self.causal_links or {},
        }

        for feat in self.selected_features:
            if self.causal_links and feat in self.causal_links:
                info = self.causal_links[feat]
                effect = info["max_effect_size"]
                p_val = info["min_p_value"]
                lags = [link["lag"] for link in info["links"]]
                strength = interpret_strength(effect)

                explanations["rationale"][feat] = (
                    f"{strength.capitalize()} causal effect (|effect|={effect:.3f}, p={p_val:.4f}). "
                    f"Affects {self.outcome} at lag(s): {lags}."
                )

        return explanations

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Filter data to selected causal features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with selected features + outcome column + non-numeric columns
        """
        # Get all columns
        all_cols = data.columns.tolist()

        # Identify numeric vs non-numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        # Columns to keep:
        # 1. Selected features (that exist in data)
        # 2. Outcome column (always preserve)
        # 3. Non-numeric columns (like dates)
        cols_to_keep = []

        # Add outcome if it exists
        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        # Add selected features that exist in data
        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        # Add all non-numeric columns
        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        # Keep only these columns, in their original order
        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result


@dataclass
class StepSelectVARLiNGAM:
    """
    Select features using Vector Autoregressive Linear Non-Gaussian Acyclic Model (VARLiNGAM).

    VARLiNGAM discovers causal relationships in multivariate time series by leveraging
    non-Gaussianity to identify causal ordering. Unlike Granger causality, it can
    discover contemporaneous (instantaneous) causal relationships.

    Best for: Non-Gaussian time series with instantaneous effects
    Complexity: O(N * p^3) where N=samples, p=features
    Assumptions: Non-Gaussianity, linearity, acyclicity, no hidden confounders

    Attributes:
        outcome: Target variable name
        lags: Number of time lags to consider (default: 1)
        top_n: Number of top causal parents to select (default: 10)
        prune: Whether to prune insignificant edges (default: True)
        threshold: Threshold for pruning edges (default: 0.1)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_varlingam(outcome='y', lags=3, prune=True, top_n=10)

    Note:
        This implementation uses a custom VARLiNGAM algorithm based on sklearn's
        FastICA and statsmodels' VAR model, avoiding the semopy dependency issue.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    lags: int = 1
    top_n: int = 10
    prune: bool = True
    threshold: float = 0.1
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectVARLiNGAM":
        """
        Discover causal structure using VARLiNGAM.

        Args:
            data: Training data (should be time-indexed or have sequential rows)
            training: Whether this is training data

        Returns:
            PreparedStepSelectVARLiNGAM with selected causal features
        """
        from sklearn.decomposition import FastICA
        from scipy import linalg

        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectVARLiNGAM(
                selected_features=[], causal_matrix=None, causal_order=[], outcome=self.outcome
            )

        # Prepare data: [outcome, predictor1, predictor2, ...]
        var_names = [self.outcome] + predictor_cols
        X = data[var_names].values

        # Create lagged data matrix
        n_samples, n_vars = X.shape

        # For VARLiNGAM, we need to:
        # 1. Apply ICA to discover contemporaneous causal structure
        # 2. Use VAR to discover lagged causal structure

        # Step 1: Contemporaneous structure using ICA
        # ICA finds unmixing matrix W such that S = W @ X.T
        # The causal order corresponds to the permutation that makes W lower triangular

        ica = FastICA(n_components=n_vars, random_state=42, max_iter=1000, tol=1e-4)

        # Fit ICA
        try:
            S = ica.fit_transform(X)  # Independent components
            W = ica.components_  # Unmixing matrix (n_vars x n_vars)
        except Exception as e:
            # ICA failed - return empty selection
            return PreparedStepSelectVARLiNGAM(
                selected_features=[], causal_matrix=None, causal_order=[], outcome=self.outcome
            )

        # Find permutation that makes W approximately lower triangular
        # This gives us the causal order
        from scipy.optimize import linear_sum_assignment

        # Use absolute values for matching
        W_abs = np.abs(W)

        # Find permutation using Hungarian algorithm
        # We want to maximize diagonal elements (minimize off-diagonal in upper triangle)
        row_ind, col_ind = linear_sum_assignment(-W_abs)

        # Apply permutation
        P = np.zeros_like(W)
        P[row_ind, col_ind] = 1
        W_perm = P @ W @ P.T

        # Causal order (indices in original variable ordering)
        causal_order_indices = col_ind

        # Estimate contemporaneous causal matrix B
        # X = B @ X + noise, where B is strictly lower triangular
        B = np.eye(n_vars) - W_perm
        B = np.tril(B, k=-1)  # Ensure strictly lower triangular

        # Step 2: Lagged structure using VAR
        # Create lagged feature matrix
        if self.lags > 0:
            X_lagged_list = []
            for lag in range(1, self.lags + 1):
                X_lag = np.roll(X, lag, axis=0)
                X_lagged_list.append(X_lag)

            # Stack lags horizontally
            X_all_lags = np.hstack(X_lagged_list)

            # Remove first 'lags' rows (invalid due to rolling)
            X_current = X[self.lags :]
            X_lagged = X_all_lags[self.lags :]

            # Estimate lagged coefficients using OLS for each variable
            # For each variable, regress on all lagged variables
            lagged_coeffs = np.zeros((n_vars, n_vars * self.lags))

            for i in range(n_vars):
                y = X_current[:, i]
                # Add small ridge for stability
                A = X_lagged.T @ X_lagged + 1e-6 * np.eye(n_vars * self.lags)
                b = X_lagged.T @ y
                coeffs = linalg.solve(A, b, assume_a="pos")
                lagged_coeffs[i, :] = coeffs
        else:
            lagged_coeffs = np.zeros((n_vars, 0))

        # Combine contemporaneous and lagged structures
        # For parent selection, we look at:
        # 1. Contemporaneous effects: B[0, j] (effect of j on outcome at same time)
        # 2. Lagged effects: lagged_coeffs[0, j::n_vars] (effect of j's lags on outcome)

        parent_scores = {}

        for j in range(1, n_vars):  # Skip outcome itself (index 0)
            var_name = var_names[j]
            score = 0.0

            # Contemporaneous effect
            score += abs(B[0, j])

            # Lagged effects (sum over all lags)
            if self.lags > 0:
                for lag in range(self.lags):
                    lag_idx = lag * n_vars + j
                    score += abs(lagged_coeffs[0, lag_idx])

            # Apply pruning threshold
            if not self.prune or score >= self.threshold:
                parent_scores[var_name] = score

        # Select top N features
        if len(parent_scores) > 0:
            sorted_parents = sorted(parent_scores.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_parents[: self.top_n]]
        else:
            selected_features = []

        # Construct full causal matrix (contemporaneous + lagged)
        causal_matrix = np.hstack([B, lagged_coeffs]) if self.lags > 0 else B

        return PreparedStepSelectVARLiNGAM(
            selected_features=selected_features,
            causal_matrix=causal_matrix,
            causal_order=[var_names[i] for i in causal_order_indices],
            outcome=self.outcome,  # Store outcome name
        )


@dataclass
class PreparedStepSelectVARLiNGAM:
    """
    Fitted VARLiNGAM feature selection step.

    Attributes:
        selected_features: List of selected causal parent features
        causal_matrix: Combined contemporaneous and lagged causal matrix
        causal_order: Discovered causal ordering of variables
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    causal_matrix: Optional[np.ndarray]
    causal_order: List[str]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Filter data to selected causal features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with selected features + outcome column + non-numeric columns
        """
        # Get all columns
        all_cols = data.columns.tolist()

        # Identify numeric vs non-numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        # Columns to keep:
        # 1. Selected features (that exist in data)
        # 2. Outcome column (always preserve)
        # 3. Non-numeric columns (like dates)
        cols_to_keep = []

        # Add outcome if it exists
        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        # Add selected features that exist in data
        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        # Add all non-numeric columns
        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        # Keep only these columns, in their original order
        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result
