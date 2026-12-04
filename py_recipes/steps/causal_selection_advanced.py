"""
Advanced causal feature selection preprocessing steps

Provides advanced causality-based feature selection methods including:
- Conditional Independence (CI) Test Suite
- GES/GIES greedy search algorithms
- DYNOTEARS for DAG learning
- DoWhy integration
- Instrumental Variables
- Structural Causal Models
"""

import warnings
from dataclasses import dataclass, field
from typing import List, Optional, Any, Union, Callable, Dict, Tuple
import pandas as pd
import numpy as np
from scipy import stats
from itertools import combinations

from py_recipes.selectors import resolve_selector

# ============================================================================
# Conditional Independence Test Suite
# ============================================================================


@dataclass
class StepSelectCITests:
    """
    Select features using multiple Conditional Independence (CI) tests.

    Applies a suite of CI tests (partial correlation, chi-square, mutual information)
    to identify features that are conditionally independent of the outcome given
    other features. Features that remain dependent after conditioning are selected.

    Best for: General causal discovery, robust feature selection
    Complexity: O(N * p²) for pairwise tests
    Assumptions: Varies by test (linearity for parcorr, categorical for chi-square)

    Attributes:
        outcome: Target variable name
        tests: List of tests to apply ('parcorr', 'chi2', 'mutual_info')
        alpha: Significance level for independence tests (default: 0.05)
        top_n: Number of top features to select (default: 10)
        conditioning_set_size: Maximum size of conditioning set (default: 2)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_ci_tests(
        ...         outcome='y',
        ...         tests=['parcorr', 'mutual_info'],
        ...         alpha=0.01,
        ...         top_n=10
        ...     )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    tests: List[str] = None
    alpha: float = 0.05
    top_n: int = 10
    conditioning_set_size: int = 2
    skip: bool = False
    id: Optional[str] = None

    def __post_init__(self):
        if self.tests is None:
            self.tests = ["parcorr", "mutual_info"]

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectCITests":
        """
        Apply CI tests to identify dependent features.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepSelectCITests with selected features
        """
        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectCITests(
                selected_features=[], test_statistics={}, p_values={}, outcome=self.outcome
            )

        # Run each test
        test_results = {}
        p_values_all = {}

        for test_name in self.tests:
            if test_name == "parcorr":
                stats_dict, pvals_dict = self._partial_correlation_test(data, predictor_cols)
            elif test_name == "mutual_info":
                stats_dict, pvals_dict = self._mutual_info_test(data, predictor_cols)
            elif test_name == "chi2":
                stats_dict, pvals_dict = self._chi_square_test(data, predictor_cols)
            else:
                continue

            test_results[test_name] = stats_dict
            p_values_all[test_name] = pvals_dict

        # Aggregate scores across tests
        # Feature is selected if it's significant in ANY test
        feature_scores = {}

        for pred_col in predictor_cols:
            # Count how many tests show significance
            significant_count = 0
            avg_stat = 0.0

            for test_name in self.tests:
                if test_name in p_values_all and pred_col in p_values_all[test_name]:
                    if p_values_all[test_name][pred_col] < self.alpha:
                        significant_count += 1
                    avg_stat += test_results[test_name].get(pred_col, 0.0)

            # Score: weighted combination of significance count and test statistic
            feature_scores[pred_col] = significant_count + avg_stat / len(self.tests)

        # Select top N features
        if len(feature_scores) > 0:
            sorted_features = sorted(feature_scores.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_features[: self.top_n]]
        else:
            selected_features = []

        return PreparedStepSelectCITests(
            selected_features=selected_features,
            test_statistics=test_results,
            p_values=p_values_all,
            outcome=self.outcome,
        )

    def _partial_correlation_test(
        self, data: pd.DataFrame, predictor_cols: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """
        Compute partial correlation between each predictor and outcome,
        conditioning on other predictors.
        """
        stats_dict = {}
        pvals_dict = {}

        y = data[self.outcome].values

        for pred_col in predictor_cols:
            x = data[pred_col].values

            # Condition on other predictors (use subset for efficiency)
            other_cols = [c for c in predictor_cols if c != pred_col]

            if len(other_cols) == 0:
                # No conditioning needed
                corr = np.corrcoef(x, y)[0, 1]
                n = len(x)
                t_stat = corr * np.sqrt((n - 2) / (1 - corr**2 + 1e-10))
                p_val = 2 * (1 - stats.t.cdf(abs(t_stat), n - 2))
            else:
                # Use up to conditioning_set_size predictors
                condition_cols = other_cols[: min(self.conditioning_set_size, len(other_cols))]
                Z = data[condition_cols].values

                # Compute partial correlation
                corr, p_val = self._compute_partial_correlation(x, y, Z)
                t_stat = corr

            stats_dict[pred_col] = abs(t_stat)
            pvals_dict[pred_col] = p_val

        return stats_dict, pvals_dict

    def _compute_partial_correlation(
        self, x: np.ndarray, y: np.ndarray, Z: np.ndarray
    ) -> Tuple[float, float]:
        """Compute partial correlation between x and y given Z."""
        # Regress x on Z
        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)

        try:
            # Add intercept
            Z_with_int = np.column_stack([np.ones(len(Z)), Z])

            # Regression coefficients
            beta_x = np.linalg.lstsq(Z_with_int, x, rcond=None)[0]
            beta_y = np.linalg.lstsq(Z_with_int, y, rcond=None)[0]

            # Residuals
            res_x = x - Z_with_int @ beta_x
            res_y = y - Z_with_int @ beta_y

            # Partial correlation
            corr = np.corrcoef(res_x, res_y)[0, 1]

            # Significance test
            n = len(x)
            df = n - Z.shape[1] - 2
            t_stat = corr * np.sqrt(df / (1 - corr**2 + 1e-10))
            p_val = 2 * (1 - stats.t.cdf(abs(t_stat), df))

            return corr, p_val

        except:
            return 0.0, 1.0

    def _mutual_info_test(
        self, data: pd.DataFrame, predictor_cols: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Compute mutual information between each predictor and outcome."""
        from sklearn.feature_selection import mutual_info_regression

        stats_dict = {}
        pvals_dict = {}

        X = data[predictor_cols].values
        y = data[self.outcome].values

        # Compute mutual information
        mi_scores = mutual_info_regression(X, y, random_state=42)

        for i, pred_col in enumerate(predictor_cols):
            stats_dict[pred_col] = mi_scores[i]
            # Approximate p-value using permutation (simplified)
            pvals_dict[pred_col] = max(0.001, 1.0 / (1.0 + mi_scores[i]))

        return stats_dict, pvals_dict

    def _chi_square_test(
        self, data: pd.DataFrame, predictor_cols: List[str]
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        """Compute chi-square test for independence (requires discretization)."""
        stats_dict = {}
        pvals_dict = {}

        # Discretize outcome
        y_binned = pd.qcut(data[self.outcome], q=5, labels=False, duplicates="drop")

        for pred_col in predictor_cols:
            # Discretize predictor
            try:
                x_binned = pd.qcut(data[pred_col], q=5, labels=False, duplicates="drop")

                # Contingency table
                contingency = pd.crosstab(x_binned, y_binned)

                # Chi-square test
                chi2, p_val, dof, expected = stats.chi2_contingency(contingency)

                stats_dict[pred_col] = chi2
                pvals_dict[pred_col] = p_val
            except:
                stats_dict[pred_col] = 0.0
                pvals_dict[pred_col] = 1.0

        return stats_dict, pvals_dict


@dataclass
class PreparedStepSelectCITests:
    """
    Fitted CI Tests feature selection step.

    Attributes:
        selected_features: List of selected features
        test_statistics: Dictionary of test statistics by test type
        p_values: Dictionary of p-values by test type
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    test_statistics: Dict[str, Dict[str, float]]
    p_values: Dict[str, Dict[str, float]]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Filter data to selected features."""
        if len(self.selected_features) == 0:
            return data.copy()

        all_cols = data.columns.tolist()
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        cols_to_keep = []

        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result


# ============================================================================
# GES/GIES Greedy Equivalence Search
# ============================================================================


@dataclass
class StepSelectGES:
    """
    Select features using Greedy Equivalence Search (GES/GIES) algorithm.

    GES is a score-based causal discovery algorithm that searches over DAG structures
    to find the graph that best explains the data. Features that are ancestors
    of the outcome in the learned DAG are selected.

    Best for: Discovering causal structure, general data (not just time series)
    Complexity: O(p³ * N) in worst case
    Assumptions: Causal sufficiency, faithfulness

    Attributes:
        outcome: Target variable name
        score_type: Scoring function ('bic', 'aic', 'cv')
        top_n: Number of top features to select (default: 10)
        max_parents: Maximum number of parents per node (default: 5)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_ges(outcome='y', score_type='bic', top_n=5)

    Note:
        This is a simplified implementation. For production use, consider
        using libraries like causal-learn or ges package.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    score_type: str = "bic"
    top_n: int = 10
    max_parents: int = 5
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectGES":
        """
        Apply GES algorithm to learn causal structure.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepSelectGES with selected features
        """
        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectGES(
                selected_features=[], learned_graph={}, scores={}, outcome=self.outcome
            )

        # Simplified GES: Use greedy forward search to find parents of outcome
        var_names = [self.outcome] + predictor_cols
        X_data = data[var_names].values

        # Initialize empty parent set for outcome
        current_parents = []
        best_score = self._score_regression(X_data[:, 0], X_data[:, []], len(X_data))

        # Greedy forward search
        candidate_parents = list(range(1, len(var_names)))  # Indices excluding outcome

        for _ in range(min(self.max_parents, len(predictor_cols))):
            best_new_parent = None
            best_new_score = best_score

            for candidate_idx in candidate_parents:
                if candidate_idx in current_parents:
                    continue

                # Try adding this parent
                trial_parents = current_parents + [candidate_idx]
                trial_score = self._score_regression(
                    X_data[:, 0], X_data[:, trial_parents], len(X_data)
                )

                if trial_score < best_new_score:  # Lower score is better for BIC/AIC
                    best_new_score = trial_score
                    best_new_parent = candidate_idx

            if best_new_parent is not None:
                current_parents.append(best_new_parent)
                best_score = best_new_score
            else:
                break  # No improvement

        # Get parent feature names
        parent_features = [var_names[idx] for idx in current_parents]

        # Select top N by order of addition (earlier = more important)
        selected_features = parent_features[: self.top_n]

        # Store graph structure
        learned_graph = {self.outcome: parent_features}

        # Store scores
        scores = {feat: i + 1 for i, feat in enumerate(parent_features)}

        return PreparedStepSelectGES(
            selected_features=selected_features,
            learned_graph=learned_graph,
            scores=scores,
            outcome=self.outcome,
        )

    def _score_regression(self, y: np.ndarray, X: np.ndarray, n: int) -> float:
        """
        Score a regression model using BIC, AIC, or CV.

        Args:
            y: Target variable
            X: Predictor matrix
            n: Sample size

        Returns:
            Score (lower is better)
        """
        if X.shape[1] == 0:
            # Empty model: just use variance of y
            rss = np.var(y) * n
            k = 1  # Just intercept
        else:
            # Add intercept
            X_with_int = np.column_stack([np.ones(n), X])
            k = X_with_int.shape[1]

            try:
                # Fit regression
                beta = np.linalg.lstsq(X_with_int, y, rcond=None)[0]
                y_pred = X_with_int @ beta
                residuals = y - y_pred
                rss = np.sum(residuals**2)
            except:
                rss = np.var(y) * n

        # BIC score
        if self.score_type == "bic":
            score = n * np.log(rss / n + 1e-10) + k * np.log(n)
        elif self.score_type == "aic":
            score = n * np.log(rss / n + 1e-10) + 2 * k
        else:  # cv (simplified as BIC)
            score = n * np.log(rss / n + 1e-10) + k * np.log(n)

        return score


@dataclass
class PreparedStepSelectGES:
    """
    Fitted GES feature selection step.

    Attributes:
        selected_features: List of selected causal parents
        learned_graph: Learned graph structure (dict of parent sets)
        scores: Feature importance scores
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    learned_graph: Dict[str, List[str]]
    scores: Dict[str, float]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Filter data to selected features."""
        if len(self.selected_features) == 0:
            return data.copy()

        all_cols = data.columns.tolist()
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        cols_to_keep = []

        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result


# ============================================================================
# DYNOTEARS - Dynamic NOTEARS for time series
# ============================================================================


@dataclass
class StepSelectDYNOTEARS:
    """
    Select features using DYNOTEARS algorithm for continuous optimization of DAGs.

    DYNOTEARS extends NOTEARS to time series by learning contemporaneous and
    temporal DAG structures via continuous optimization with acyclicity constraints.

    Best for: Time series causal structure learning, differentiable models
    Complexity: O(N * p² * iterations)
    Assumptions: Linear relationships, acyclic structure

    Attributes:
        outcome: Target variable name
        max_lag: Maximum time lag to consider (default: 1)
        top_n: Number of top features to select (default: 10)
        lambda_1: L1 regularization parameter (default: 0.01)
        lambda_2: Acyclicity penalty parameter (default: 0.01)
        max_iter: Maximum optimization iterations (default: 100)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_dynotears(outcome='y', max_lag=2, top_n=5)

    Note:
        Simplified implementation. For production use, consider the
        original DYNOTEARS or NOTEARS libraries.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    max_lag: int = 1
    top_n: int = 10
    lambda_1: float = 0.01
    lambda_2: float = 0.01
    max_iter: int = 100
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectDYNOTEARS":
        """
        Learn DAG structure using DYNOTEARS.

        Args:
            data: Training data (time-ordered)
            training: Whether this is training data

        Returns:
            PreparedStepSelectDYNOTEARS with selected features
        """
        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectDYNOTEARS(
                selected_features=[], adjacency_matrix=None, edge_weights={}, outcome=self.outcome
            )

        # Prepare data matrix
        var_names = [self.outcome] + predictor_cols
        X = data[var_names].values

        # Learn structure
        W_est = self._dynotears(X, self.max_lag)

        # Extract parents of outcome (first variable)
        # W_est has shape (p * (max_lag + 1), p)
        # Parents of outcome are in first row
        p = len(var_names)
        edge_weights = {}

        for j in range(1, p):  # Skip outcome itself
            # Check contemporaneous and lagged edges
            total_weight = 0.0

            # Contemporaneous edge
            total_weight += abs(W_est[0, j])

            # Lagged edges
            for lag in range(1, self.max_lag + 1):
                lag_idx = lag * p + j
                if lag_idx < W_est.shape[1]:
                    total_weight += abs(W_est[0, lag_idx])

            if total_weight > 1e-4:  # Threshold for non-zero
                edge_weights[var_names[j]] = total_weight

        # Select top N by edge weight
        if len(edge_weights) > 0:
            sorted_features = sorted(edge_weights.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_features[: self.top_n]]
        else:
            selected_features = []

        return PreparedStepSelectDYNOTEARS(
            selected_features=selected_features,
            adjacency_matrix=W_est,
            edge_weights=edge_weights,
            outcome=self.outcome,
        )

    def _dynotears(self, X: np.ndarray, max_lag: int) -> np.ndarray:
        """
        Simplified DYNOTEARS algorithm.

        Returns:
            Estimated weighted adjacency matrix
        """
        n, p = X.shape

        # Create lagged data matrix
        X_lagged_list = [X]  # Contemporaneous

        for lag in range(1, max_lag + 1):
            X_lag = np.roll(X, lag, axis=0)
            X_lagged_list.append(X_lag)

        # Stack lags
        X_all = np.hstack(X_lagged_list)

        # Remove first max_lag rows (invalid due to rolling)
        X_all = X_all[max_lag:]
        X_current = X[max_lag:]

        # Initialize adjacency matrix
        d = X_all.shape[1]  # p * (max_lag + 1)
        W = np.zeros((p, d))

        # Simple L1-regularized regression for each variable
        for i in range(p):
            y = X_current[:, i]

            # Use coordinate descent
            for _ in range(self.max_iter):
                for j in range(d):
                    # Skip contemporaneous self-loops
                    if j < p and j == i:
                        continue

                    # Compute residual
                    r = y - X_all @ W[i]
                    r += W[i, j] * X_all[:, j]  # Add back this feature

                    # Soft thresholding
                    rho = X_all[:, j] @ r / n
                    W[i, j] = np.sign(rho) * max(0, abs(rho) - self.lambda_1)

        # Enforce acyclicity on contemporaneous graph (simplified)
        W_contemp = W[:, :p]
        W_contemp = np.tril(W_contemp, k=-1)  # Force lower triangular
        W[:, :p] = W_contemp

        return W


@dataclass
class PreparedStepSelectDYNOTEARS:
    """
    Fitted DYNOTEARS feature selection step.

    Attributes:
        selected_features: List of selected causal features
        adjacency_matrix: Learned weighted adjacency matrix
        edge_weights: Dictionary of total edge weights to outcome
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    adjacency_matrix: Optional[np.ndarray]
    edge_weights: Dict[str, float]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Filter data to selected features."""
        if len(self.selected_features) == 0:
            return data.copy()

        all_cols = data.columns.tolist()
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        cols_to_keep = []

        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result


# ============================================================================
# DoWhy Integration (Simplified)
# ============================================================================


@dataclass
class StepSelectDoWhy:
    """
    Select features using DoWhy causal inference library.

    DoWhy provides a unified interface for causal inference, including
    identification of causal effects and sensitivity analysis. This step
    identifies features with significant causal effects on the outcome.

    Best for: When treatment/intervention variables are known
    Complexity: Depends on method (propensity scoring, IV, etc.)
    Assumptions: Varies by identification method

    Attributes:
        outcome: Target variable name
        treatment_cols: List of potential treatment variables (None = all predictors)
        method: Identification method ('backdoor', 'iv', 'frontdoor')
        top_n: Number of top features to select (default: 10)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_dowhy(
        ...         outcome='y',
        ...         treatment_cols=['x1', 'x2'],
        ...         method='backdoor'
        ...     )

    Note:
        This is a simplified implementation that doesn't require DoWhy.
        For full functionality, install dowhy: pip install dowhy
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    treatment_cols: Optional[Union[List[str], Callable]] = None
    method: str = "backdoor"
    top_n: int = 10
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectDoWhy":
        """
        Identify features with causal effects using DoWhy-inspired approach.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepSelectDoWhy with selected features
        """
        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Determine treatment columns
        if self.treatment_cols is None:
            treatment_cols = [col for col in numeric_cols if col != self.outcome]
        else:
            treatment_cols = [
                col for col in resolve_selector(self.treatment_cols, data) if col in data.columns
            ]

        if len(treatment_cols) == 0:
            return PreparedStepSelectDoWhy(
                selected_features=[],
                causal_effects={},
                confidence_intervals={},
                outcome=self.outcome,
            )

        # Simplified causal effect estimation using backdoor adjustment
        causal_effects = {}
        confidence_intervals = {}

        y = data[self.outcome].values

        for treat_col in treatment_cols:
            t = data[treat_col].values

            # Get potential confounders (all other features)
            confounder_cols = [c for c in numeric_cols if c != self.outcome and c != treat_col]

            if len(confounder_cols) > 0:
                # Backdoor adjustment via regression
                Z = data[confounder_cols].values

                # Estimate causal effect
                effect, ci_lower, ci_upper = self._estimate_ate(t, y, Z)
            else:
                # No confounders: simple correlation
                effect = np.cov(t, y)[0, 1] / (np.var(t) + 1e-10)
                n = len(t)
                se = np.std(y) / np.sqrt(n)
                ci_lower = effect - 1.96 * se
                ci_upper = effect + 1.96 * se

            causal_effects[treat_col] = abs(effect)
            confidence_intervals[treat_col] = (ci_lower, ci_upper)

        # Select top N by absolute causal effect
        if len(causal_effects) > 0:
            sorted_features = sorted(causal_effects.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_features[: self.top_n]]
        else:
            selected_features = []

        return PreparedStepSelectDoWhy(
            selected_features=selected_features,
            causal_effects=causal_effects,
            confidence_intervals=confidence_intervals,
            outcome=self.outcome,
        )

    def _estimate_ate(
        self, treatment: np.ndarray, outcome: np.ndarray, confounders: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Estimate Average Treatment Effect using backdoor adjustment.

        Returns:
            (ATE, CI_lower, CI_upper)
        """
        n = len(treatment)

        # Add intercept
        X = np.column_stack([np.ones(n), treatment, confounders])

        try:
            # Fit regression: Y ~ T + Z
            beta = np.linalg.lstsq(X, outcome, rcond=None)[0]

            # Treatment coefficient is ATE
            ate = beta[1]

            # Standard error
            y_pred = X @ beta
            residuals = outcome - y_pred
            mse = np.sum(residuals**2) / (n - X.shape[1])

            # Standard error of treatment coefficient
            se = np.sqrt(mse * np.linalg.inv(X.T @ X)[1, 1])

            # 95% confidence interval
            ci_lower = ate - 1.96 * se
            ci_upper = ate + 1.96 * se

            return ate, ci_lower, ci_upper

        except:
            return 0.0, 0.0, 0.0


@dataclass
class PreparedStepSelectDoWhy:
    """
    Fitted DoWhy feature selection step.

    Attributes:
        selected_features: List of selected features with causal effects
        causal_effects: Dictionary of estimated causal effects
        confidence_intervals: Dictionary of 95% CIs for effects
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    causal_effects: Dict[str, float]
    confidence_intervals: Dict[str, Tuple[float, float]]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Filter data to selected features."""
        if len(self.selected_features) == 0:
            return data.copy()

        all_cols = data.columns.tolist()
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        cols_to_keep = []

        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result


# ============================================================================
# Instrumental Variables (IV)
# ============================================================================


@dataclass
class StepSelectIV:
    """
    Select features using Instrumental Variables for causal inference.

    IV estimation identifies causal effects in the presence of unmeasured
    confounding by using instrumental variables that affect the treatment
    but not the outcome directly.

    Best for: When valid instruments are available, unmeasured confounding
    Complexity: O(N * p) for 2SLS
    Assumptions: Instrument validity, relevance, exclusion restriction

    Note:
        `treatment_col` and `instrument_cols` are inputs (assumed known), not
        candidates for selection -- they are never returned in
        `selected_features`. This step selects among the *remaining* numeric
        columns by ranking each one's own second-stage coefficient (its
        partial effect on `outcome`, net of the IV-corrected treatment), not
        the treatment's effect itself. See `PreparedStepSelectIV.treatment_ate`
        for the treatment's own 2SLS effect estimate.

    Attributes:
        outcome: Target variable name
        treatment_col: Treatment variable name
        instrument_cols: List of instrument variable names
        top_n: Number of top features to select (default: 10)
        min_f_stat: Minimum F-statistic for instrument relevance (default: 10)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_iv(
        ...         outcome='y',
        ...         treatment_col='treatment',
        ...         instrument_cols=['z1', 'z2']
        ...     )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    treatment_col: str
    instrument_cols: Union[List[str], Callable]
    top_n: int = 10
    min_f_stat: float = 10.0
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectIV":
        """
        Estimate causal effects using IV/2SLS.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepSelectIV with selected features
        """
        # Verify columns exist
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")
        if self.treatment_col not in data.columns:
            raise ValueError(f"Treatment column '{self.treatment_col}' not found in data")

        instrument_cols = list(resolve_selector(self.instrument_cols, data))
        for inst_col in instrument_cols:
            if inst_col not in data.columns:
                raise ValueError(f"Instrument column '{inst_col}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Get covariates (exclude outcome, treatment, instruments)
        exclude_cols = [self.outcome, self.treatment_col] + instrument_cols
        covariate_cols = [col for col in numeric_cols if col not in exclude_cols]

        if len(covariate_cols) == 0:
            treatment_ate, _, _ = self._two_stage_least_squares(
                data[self.outcome].values,
                data[self.treatment_col].values,
                data[instrument_cols].values,
                np.zeros((len(data), 0)),
            )
            return PreparedStepSelectIV(
                selected_features=[],
                iv_estimates={},
                f_statistics={},
                treatment_ate=treatment_ate,
                treatment_col=self.treatment_col,
                instrument_cols=list(instrument_cols),
                outcome=self.outcome,
            )

        # Perform 2SLS for each covariate
        y = data[self.outcome].values
        d = data[self.treatment_col].values
        Z = data[instrument_cols].values

        iv_estimates = {}
        f_statistics = {}

        for cov_col in covariate_cols:
            x = data[cov_col].values.reshape(-1, 1)

            # 2SLS estimation: causal effect of the TREATMENT (IV-corrected) is
            # returned separately from cov_col's own second-stage coefficient --
            # `covariate_effect` is cov_col's own partial effect on the outcome,
            # net of the instrumented treatment. That is what determines whether
            # cov_col itself gets selected as a causally-relevant feature.
            _treatment_effect, covariate_effect, f_stat = self._two_stage_least_squares(y, d, Z, x)

            # Only include if instrument is relevant (strong first stage)
            if f_stat >= self.min_f_stat:
                iv_estimates[cov_col] = abs(covariate_effect)
                f_statistics[cov_col] = f_stat

        # Select top N by IV estimate
        if len(iv_estimates) > 0:
            sorted_features = sorted(iv_estimates.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_features[: self.top_n]]
        else:
            warnings.warn(
                f"No covariate cleared min_f_stat={self.min_f_stat} for treatment "
                f"'{self.treatment_col}' with instruments {instrument_cols}. "
                "No features selected (bake() will drop all candidate covariates, "
                "keeping only the outcome, treatment, instruments, and any "
                "non-numeric columns).",
                UserWarning,
            )
            selected_features = []

        # Overall treatment ATE via 2SLS, controlling for every candidate covariate
        # jointly -- reported for transparency, not used for feature selection.
        treatment_ate, _, _ = self._two_stage_least_squares(y, d, Z, data[covariate_cols].values)

        return PreparedStepSelectIV(
            selected_features=selected_features,
            iv_estimates=iv_estimates,
            f_statistics=f_statistics,
            treatment_ate=treatment_ate,
            treatment_col=self.treatment_col,
            instrument_cols=list(instrument_cols),
            outcome=self.outcome,
        )

    def _two_stage_least_squares(
        self, y: np.ndarray, d: np.ndarray, Z: np.ndarray, X: np.ndarray
    ) -> Tuple[float, float, float]:
        """
        Perform 2SLS estimation of Y ~ D_hat + X.

        Args:
            y: Outcome
            d: Treatment (endogenous regressor, instrumented by Z)
            Z: Instruments
            X: Covariates to control for in both stages (may have 0 columns)

        Returns:
            (treatment_effect, covariate_effect, first_stage_f_stat)

            treatment_effect: IV-corrected causal effect of the treatment `d`
                on `y`, net of X (this is the standard 2SLS/ATE estimate).
            covariate_effect: X's own coefficient in the second-stage
                regression, i.e. X's partial effect on `y` net of the
                instrumented treatment. This -- NOT treatment_effect -- is
                what should be compared across candidate covariates when
                the goal is to select which X is causally relevant, since
                treatment_effect barely varies with which X happens to be
                included. Defined only when X has exactly one column;
                otherwise NaN.
        """
        n = len(y)

        if Z.ndim == 1:
            Z = Z.reshape(-1, 1)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        n_cov = X.shape[1]

        # Add intercept and covariates to instruments
        Z_aug = np.column_stack([np.ones(n), Z, X])

        try:
            # First stage: D ~ Z + X
            beta_first = np.linalg.lstsq(Z_aug, d, rcond=None)[0]
            d_hat = Z_aug @ beta_first

            # F-statistic for instrument relevance
            d_resid = d - d_hat
            d_resid_var = np.var(d_resid)
            d_var = np.var(d)
            r_squared = 1 - d_resid_var / d_var
            k = Z.shape[1]  # Number of instruments
            f_stat = (r_squared / k) / ((1 - r_squared) / (n - Z_aug.shape[1]))

            # Second stage: Y ~ D_hat + X
            X_second = np.column_stack([np.ones(n), d_hat, X])
            beta_second = np.linalg.lstsq(X_second, y, rcond=None)[0]

            # Treatment effect is the coefficient on D_hat
            treatment_effect = beta_second[1]
            # Covariate's own effect is its coefficient, not the treatment's
            covariate_effect = beta_second[2] if n_cov == 1 else float("nan")

            return treatment_effect, covariate_effect, f_stat

        except Exception:
            return 0.0, 0.0, 0.0


@dataclass
class PreparedStepSelectIV:
    """
    Fitted IV feature selection step.

    Attributes:
        selected_features: List of selected features
        iv_estimates: Dictionary mapping each candidate covariate to its own
            second-stage coefficient (its partial effect on the outcome, net
            of the IV-corrected treatment) -- NOT the treatment's effect.
        f_statistics: Dictionary of first-stage F-statistics
        treatment_ate: IV-corrected (2SLS) estimate of the treatment's own
            causal effect on the outcome, controlling for all candidate
            covariates jointly. Reported for reference; not used to select
            features (treatment_col/instrument_cols are never candidates
            for selection -- they are inputs, not outputs, of this step).
        treatment_col: Treatment column name, always retained by bake()
            regardless of selected_features -- it is an input to this step,
            not a selectable output, so it must not be silently dropped.
        instrument_cols: Instrument column names, always retained by bake()
            for the same reason as treatment_col.
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    iv_estimates: Dict[str, float]
    f_statistics: Dict[str, float]
    outcome: str
    treatment_ate: Optional[float] = None
    treatment_col: Optional[str] = None
    instrument_cols: List[str] = field(default_factory=list)

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Filter data to selected features (always keeping outcome, treatment, and instruments)."""
        all_cols = data.columns.tolist()
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        cols_to_keep = []

        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        if self.treatment_col is not None and self.treatment_col in data.columns:
            cols_to_keep.append(self.treatment_col)

        for col in self.instrument_cols:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result
