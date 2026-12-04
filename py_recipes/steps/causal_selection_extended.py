"""
Extended causal feature selection preprocessing steps

Provides additional causality-based feature selection methods beyond PCMCI and VARLiNGAM.
"""

import warnings
from dataclasses import dataclass
from typing import List, Optional, Any, Union, Callable, Dict, Tuple
import pandas as pd
import numpy as np
from scipy import stats
from scipy.special import digamma
from py_recipes.selectors import resolve_selector

# ============================================================================
# Transfer Entropy
# ============================================================================


@dataclass
class StepSelectTransferEntropy:
    """
    Select features using Transfer Entropy for nonlinear causal detection.

    Transfer Entropy (TE) quantifies directed information transfer from source
    to target variables. Unlike Granger causality, TE can detect nonlinear
    causal relationships without assuming specific functional forms.

    Best for: Nonlinear time series causality, complex dynamics
    Complexity: O(N * p * k^d) where k=bins, d=embedding dimension
    Assumptions: Sufficient samples for entropy estimation

    Attributes:
        outcome: Target variable name
        k: Number of bins for discretization (default: 5)
        embedding_dim: Embedding dimension for history (default: 1)
        delay: Time delay for embedding (default: 1)
        top_n: Number of top causal features to select (default: 10)
        significance_level: Significance threshold for permutation test (default: 0.05)
        n_permutations: Number of permutations for significance testing (default: 100)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_transfer_entropy(outcome='y', k=5, embedding_dim=2, top_n=10)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    k: int = 5
    embedding_dim: int = 1
    delay: int = 1
    top_n: int = 10
    significance_level: float = 0.05
    n_permutations: int = 100
    skip: bool = False
    id: Optional[str] = None

    def prep(
        self, data: pd.DataFrame, training: bool = True
    ) -> "PreparedStepSelectTransferEntropy":
        """
        Calculate Transfer Entropy from predictors to outcome.

        Args:
            data: Training data (should be time-ordered)
            training: Whether this is training data

        Returns:
            PreparedStepSelectTransferEntropy with selected features
        """
        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectTransferEntropy(
                selected_features=[], te_scores={}, p_values={}, outcome=self.outcome
            )

        # Calculate Transfer Entropy for each predictor
        te_scores = {}
        p_values = {}

        target_series = data[self.outcome].values

        for pred_col in predictor_cols:
            source_series = data[pred_col].values

            # Calculate TE
            te_value = self._calculate_transfer_entropy(
                source=source_series,
                target=target_series,
                k=self.k,
                embedding_dim=self.embedding_dim,
                delay=self.delay,
            )

            # Permutation test for significance
            if self.n_permutations > 0:
                p_value = self._permutation_test(
                    source=source_series,
                    target=target_series,
                    te_observed=te_value,
                    n_permutations=self.n_permutations,
                )
            else:
                p_value = 0.0  # No significance test

            te_scores[pred_col] = te_value
            p_values[pred_col] = p_value

        # Filter by significance
        significant_features = {
            col: score
            for col, score in te_scores.items()
            if p_values[col] < self.significance_level
        }

        # Select top N by TE value
        if len(significant_features) > 0:
            sorted_features = sorted(significant_features.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_features[: self.top_n]]
        else:
            warnings.warn(
                f"No features had Transfer Entropy significant at "
                f"significance_level={self.significance_level} for outcome "
                f"'{self.outcome}'. Keeping all features.",
                UserWarning,
            )
            selected_features = list(predictor_cols)

        return PreparedStepSelectTransferEntropy(
            selected_features=selected_features,
            te_scores=te_scores,
            p_values=p_values,
            outcome=self.outcome,
        )

    def _calculate_transfer_entropy(
        self, source: np.ndarray, target: np.ndarray, k: int, embedding_dim: int, delay: int
    ) -> float:
        """
        Calculate Transfer Entropy from source to target.

        TE(X→Y) = H(Y_future | Y_past) - H(Y_future | Y_past, X_past)

        where H is Shannon entropy.
        """
        # Discretize data into k bins
        source_binned = self._discretize(source, k)
        target_binned = self._discretize(target, k)

        # Create embedded histories
        max_lag = embedding_dim * delay
        n = len(target) - max_lag - 1

        if n < 10:
            return 0.0  # Not enough data

        # Y_future: target at t+1
        y_future = target_binned[max_lag + 1 :]

        # Y_past: target history (embedded)
        y_past = np.zeros((n, embedding_dim), dtype=int)
        for i in range(embedding_dim):
            lag = (i + 1) * delay
            y_past[:, i] = target_binned[max_lag + 1 - lag : -lag if lag > 0 else None]

        # X_past: source history (embedded)
        x_past = np.zeros((n, embedding_dim), dtype=int)
        for i in range(embedding_dim):
            lag = (i + 1) * delay
            x_past[:, i] = source_binned[max_lag + 1 - lag : -lag if lag > 0 else None]

        # Convert to joint states
        y_past_state = self._to_joint_state(y_past, k)
        x_past_state = self._to_joint_state(x_past, k)

        # Calculate entropies
        # H(Y_future | Y_past)
        h_y_given_ypast = self._conditional_entropy(y_future, y_past_state, k)

        # H(Y_future | Y_past, X_past)
        joint_past = y_past_state * (k**embedding_dim) + x_past_state
        h_y_given_ypast_xpast = self._conditional_entropy(
            y_future, joint_past, k * (k ** (2 * embedding_dim))
        )

        # Transfer Entropy
        te = h_y_given_ypast - h_y_given_ypast_xpast

        return max(0.0, te)  # TE should be non-negative

    def _discretize(self, data: np.ndarray, k: int) -> np.ndarray:
        """Discretize continuous data into k bins."""
        # Equal-frequency binning
        bins = np.percentile(data, np.linspace(0, 100, k + 1))
        bins = np.unique(bins)  # Remove duplicates

        if len(bins) <= 1:
            return np.zeros(len(data), dtype=int)

        return np.digitize(data, bins[1:-1], right=False)

    def _to_joint_state(self, states: np.ndarray, k: int) -> np.ndarray:
        """Convert multi-dimensional states to single joint state index."""
        n, d = states.shape
        joint = np.zeros(n, dtype=int)

        for i in range(d):
            joint += states[:, i] * (k**i)

        return joint

    def _conditional_entropy(self, y: np.ndarray, x: np.ndarray, max_states: int) -> float:
        """Calculate conditional entropy H(Y|X)."""
        # Count joint occurrences
        joint_counts = {}
        x_counts = {}

        for yi, xi in zip(y, x):
            key = (xi, yi)
            joint_counts[key] = joint_counts.get(key, 0) + 1
            x_counts[xi] = x_counts.get(xi, 0) + 1

        n = len(y)
        h = 0.0

        # H(Y|X) = sum_x P(X=x) * H(Y|X=x)
        for xi, count_x in x_counts.items():
            p_x = count_x / n
            h_y_given_x = 0.0

            for yi in range(max_states):
                count_joint = joint_counts.get((xi, yi), 0)
                if count_joint > 0:
                    p_y_given_x = count_joint / count_x
                    h_y_given_x -= p_y_given_x * np.log2(p_y_given_x + 1e-10)

            h += p_x * h_y_given_x

        return h

    def _permutation_test(
        self, source: np.ndarray, target: np.ndarray, te_observed: float, n_permutations: int
    ) -> float:
        """
        Permutation test for statistical significance of Transfer Entropy.

        Returns:
            p-value: proportion of permutations with TE >= observed
        """
        count_higher = 0

        for _ in range(n_permutations):
            # Shuffle source to break causal relationship
            source_shuffled = np.random.permutation(source)

            te_perm = self._calculate_transfer_entropy(
                source=source_shuffled,
                target=target,
                k=self.k,
                embedding_dim=self.embedding_dim,
                delay=self.delay,
            )

            if te_perm >= te_observed:
                count_higher += 1

        p_value = (count_higher + 1) / (n_permutations + 1)
        return p_value


@dataclass
class PreparedStepSelectTransferEntropy:
    """
    Fitted Transfer Entropy feature selection step.

    Attributes:
        selected_features: List of selected causal features
        te_scores: Dictionary of Transfer Entropy scores for each feature
        p_values: Dictionary of p-values from permutation tests
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    te_scores: Dict[str, float]
    p_values: Dict[str, float]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Filter data to selected causal features.

        Args:
            data: Data to transform

        Returns:
            DataFrame with selected features + outcome column + non-numeric columns
        """
        if len(self.selected_features) == 0:
            return data.copy()

        # Get all columns
        all_cols = data.columns.tolist()

        # Identify numeric vs non-numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        # Columns to keep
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


# ============================================================================
# Causal Impact
# ============================================================================


@dataclass
class StepSelectCausalImpact:
    """
    Select features using Causal Impact analysis for intervention effects.

    Causal Impact analyzes the effect of an intervention (treatment) on a time series
    by constructing a synthetic control from predictor variables. Features with
    strong predictive power for the outcome are selected.

    Best for: Intervention analysis, treatment effect estimation
    Complexity: O(N * p) for Bayesian regression
    Assumptions: Pre-intervention period for training, stable relationships

    Attributes:
        outcome: Target variable name
        intervention_index: Index where intervention occurred (int or date string)
        top_n: Number of top predictive features to select (default: 10)
        prior_level_sd: Prior std for level component (default: 0.01)
        n_samples: Number of MCMC samples (default: 1000)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_causal_impact(
        ...         outcome='sales',
        ...         intervention_index=100,
        ...         top_n=5
        ...     )

    Note:
        This implementation uses a simplified Bayesian structural time series model
        without requiring the Google CausalImpact R package.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    intervention_index: Union[int, str]
    top_n: int = 10
    prior_level_sd: float = 0.01
    n_samples: int = 1000
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectCausalImpact":
        """
        Identify features with strong predictive power using Causal Impact framework.

        Args:
            data: Training data
            training: Whether this is training data

        Returns:
            PreparedStepSelectCausalImpact with selected features
        """
        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get intervention index
        if isinstance(self.intervention_index, str):
            # Assume it's a date and data has date index
            intervention_idx = data.index.get_loc(self.intervention_index)
        else:
            intervention_idx = self.intervention_index

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectCausalImpact(
                selected_features=[], feature_weights={}, r_squared={}, outcome=self.outcome
            )

        # Use pre-intervention data for training
        pre_data = data.iloc[:intervention_idx]

        if len(pre_data) < 10:
            return PreparedStepSelectCausalImpact(
                selected_features=[], feature_weights={}, r_squared={}, outcome=self.outcome
            )

        # Fit Bayesian regression for each predictor
        feature_weights = {}
        r_squared = {}

        y_pre = pre_data[self.outcome].values

        for pred_col in predictor_cols:
            X_pred = pre_data[pred_col].values.reshape(-1, 1)

            # Simple Bayesian linear regression
            weight, r2 = self._bayesian_regression(X_pred, y_pre)

            feature_weights[pred_col] = abs(weight)  # Use absolute weight
            r_squared[pred_col] = r2

        # Select top N by absolute weight and R²
        # Combined score: weight * R²
        combined_scores = {col: feature_weights[col] * r_squared[col] for col in predictor_cols}

        sorted_features = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)

        selected_features = [name for name, _ in sorted_features[: self.top_n]]

        return PreparedStepSelectCausalImpact(
            selected_features=selected_features,
            feature_weights=feature_weights,
            r_squared=r_squared,
            outcome=self.outcome,
        )

    def _bayesian_regression(self, X: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
        """
        Simplified Bayesian linear regression.

        Returns:
            (weight, R²) tuple
        """
        # OLS estimate as posterior mean with flat prior
        X_centered = X - X.mean()
        y_centered = y - y.mean()

        # Avoid division by zero
        X_var = X_centered.var()
        if X_var < 1e-10:
            return 0.0, 0.0

        # Beta = Cov(X, y) / Var(X)
        beta = np.cov(X_centered.flatten(), y_centered)[0, 1] / X_var

        # R²
        y_pred = beta * X_centered + y.mean()
        ss_res = ((y - y_pred) ** 2).sum()
        ss_tot = ((y - y.mean()) ** 2).sum()

        if ss_tot < 1e-10:
            r2 = 0.0
        else:
            r2 = 1 - ss_res / ss_tot

        return beta, max(0.0, r2)


@dataclass
class PreparedStepSelectCausalImpact:
    """
    Fitted Causal Impact feature selection step.

    Attributes:
        selected_features: List of selected predictive features
        feature_weights: Dictionary of regression weights for each feature
        r_squared: Dictionary of R² values for each feature
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    feature_weights: Dict[str, float]
    r_squared: Dict[str, float]
    outcome: str

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Filter data to selected features."""
        if len(self.selected_features) == 0:
            return data.copy()

        # Get all columns
        all_cols = data.columns.tolist()

        # Identify numeric vs non-numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        non_numeric_cols = [col for col in all_cols if col not in numeric_cols]

        # Columns to keep
        cols_to_keep = []

        # Add outcome if it exists
        if self.outcome in data.columns:
            cols_to_keep.append(self.outcome)

        # Add selected features
        for col in self.selected_features:
            if col in data.columns and col not in cols_to_keep:
                cols_to_keep.append(col)

        # Add non-numeric columns
        for col in non_numeric_cols:
            if col not in cols_to_keep:
                cols_to_keep.append(col)

        # Keep columns in original order
        result_cols = [col for col in all_cols if col in cols_to_keep]
        result = data[result_cols].copy()

        return result


# ============================================================================
# Convergent Cross Mapping (CCM)
# ============================================================================


@dataclass
class StepSelectCCM:
    """
    Select features using Convergent Cross Mapping for nonlinear causality in dynamical systems.

    CCM detects causality in coupled dynamical systems by testing if the historical
    record of one variable can be used to estimate the other. Unlike correlation,
    CCM can identify causality in deterministic nonlinear systems.

    Best for: Nonlinear dynamical systems, ecological data, coupled oscillators
    Complexity: O(N² * p) for nearest neighbor search
    Assumptions: Deterministic dynamics, sufficient data length

    Attributes:
        outcome: Target variable name
        embedding_dim: Embedding dimension for attractor reconstruction (default: 3)
        tau: Time delay for embedding (default: 1)
        lib_sizes: Library sizes to test for convergence (default: range)
        top_n: Number of top causal features to select (default: 10)
        n_neighbors: Number of nearest neighbors for prediction (default: None, uses E+1)
        skip: Skip this step during prep/bake
        id: Unique identifier for this step

    Example:
        >>> recipe()
        ...     .step_select_ccm(outcome='y', embedding_dim=3, tau=1, top_n=5)

    Reference:
        Sugihara et al. (2012). "Detecting Causality in Complex Ecosystems". Science.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    embedding_dim: int = 3
    tau: int = 1
    lib_sizes: Optional[List[int]] = None
    top_n: int = 10
    n_neighbors: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepSelectCCM":
        """
        Calculate CCM scores from predictors to outcome.

        Args:
            data: Training data (should be time-ordered)
            training: Whether this is training data

        Returns:
            PreparedStepSelectCCM with selected features
        """
        # Verify outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome column '{self.outcome}' not found in data")

        # Get all numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()

        # Separate predictors (exclude outcome)
        predictor_cols = [col for col in numeric_cols if col != self.outcome]

        if len(predictor_cols) == 0:
            return PreparedStepSelectCCM(
                selected_features=[], ccm_scores={}, convergence_slopes={}, outcome=self.outcome
            )

        # Set default library sizes
        n = len(data)
        if self.lib_sizes is None:
            # Test multiple library sizes for convergence
            lib_sizes = [max(10, int(n * f)) for f in [0.1, 0.3, 0.5, 0.7, 0.9]]
        else:
            lib_sizes = self.lib_sizes

        # Set default number of neighbors (E+1 following Sugihara)
        n_neighbors = self.n_neighbors if self.n_neighbors is not None else self.embedding_dim + 1

        # Calculate CCM for each predictor
        ccm_scores = {}
        convergence_slopes = {}

        target_series = data[self.outcome].values

        for pred_col in predictor_cols:
            source_series = data[pred_col].values

            # CCM: X causes Y if shadow manifold of Y can predict X
            # We test if Y's manifold can cross-map to X
            ccm_values = []

            for lib_size in lib_sizes:
                ccm_val = self._ccm_at_lib_size(
                    target=target_series,
                    source=source_series,
                    lib_size=lib_size,
                    E=self.embedding_dim,
                    tau=self.tau,
                    nn=n_neighbors,
                )
                ccm_values.append(ccm_val)

            # Use maximum CCM value as score
            max_ccm = max(ccm_values) if ccm_values else 0.0
            ccm_scores[pred_col] = max_ccm

            # Calculate convergence: slope of CCM vs library size
            # Positive slope indicates convergence (evidence of causality)
            if len(ccm_values) > 1:
                slope = np.polyfit(lib_sizes, ccm_values, 1)[0]
                convergence_slopes[pred_col] = slope
            else:
                convergence_slopes[pred_col] = 0.0

        # Select top N by CCM score and positive convergence
        # Filter for positive convergence first
        converging_features = {
            col: ccm_scores[col] for col in predictor_cols if convergence_slopes[col] > 0
        }

        if len(converging_features) > 0:
            sorted_features = sorted(converging_features.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_features[: self.top_n]]
        else:
            # If no converging features, select by CCM score alone
            sorted_features = sorted(ccm_scores.items(), key=lambda x: x[1], reverse=True)
            selected_features = [name for name, _ in sorted_features[: self.top_n]]

        return PreparedStepSelectCCM(
            selected_features=selected_features,
            ccm_scores=ccm_scores,
            convergence_slopes=convergence_slopes,
            outcome=self.outcome,
        )

    def _ccm_at_lib_size(
        self, target: np.ndarray, source: np.ndarray, lib_size: int, E: int, tau: int, nn: int
    ) -> float:
        """
        Calculate CCM at a specific library size.

        CCM(X→Y) measures how well Y's shadow manifold can predict X.
        """
        # Get valid indices after embedding — check bounds BEFORE
        # allocating the shadow manifold, since a too-short series
        # (n < 0) would make np.zeros((n, E)) raise ValueError.
        max_lag = (E - 1) * tau
        n = len(target) - max_lag

        if n < nn + 1 or lib_size > n:
            return 0.0

        # Create shadow manifold for target (Y)
        target_manifold = self._create_shadow_manifold(target, E, tau)

        # Randomly sample library points
        lib_indices = np.random.choice(n, size=min(lib_size, n), replace=False)

        # For each library point, find nearest neighbors and predict source
        predictions = []
        actuals = []

        for i in lib_indices:
            # Find k nearest neighbors in target manifold
            query_point = target_manifold[i]
            distances = np.linalg.norm(target_manifold - query_point, axis=1)

            # Exclude self
            distances[i] = np.inf

            # Get k nearest neighbor indices
            nn_indices = np.argsort(distances)[:nn]

            # Weight by inverse distance
            nn_distances = distances[nn_indices]
            weights = 1.0 / (nn_distances + 1e-10)
            weights /= weights.sum()

            # Predict source value using weighted average
            pred_value = np.dot(weights, source[nn_indices + max_lag])

            predictions.append(pred_value)
            actuals.append(source[i + max_lag])

        # Calculate correlation as CCM score
        if len(predictions) > 1:
            ccm_score = np.corrcoef(predictions, actuals)[0, 1]
            return max(0.0, ccm_score)  # Ensure non-negative
        else:
            return 0.0

    def _create_shadow_manifold(self, series: np.ndarray, E: int, tau: int) -> np.ndarray:
        """
        Create shadow manifold using time delay embedding.

        Args:
            series: Time series
            E: Embedding dimension
            tau: Time delay

        Returns:
            Shadow manifold of shape (n_points, E)
        """
        max_lag = (E - 1) * tau
        n = len(series) - max_lag

        manifold = np.zeros((n, E))

        for i in range(E):
            lag = i * tau
            manifold[:, i] = series[lag : lag + n]

        return manifold


@dataclass
class PreparedStepSelectCCM:
    """
    Fitted CCM feature selection step.

    Attributes:
        selected_features: List of selected causal features
        ccm_scores: Dictionary of maximum CCM scores for each feature
        convergence_slopes: Dictionary of convergence slopes
        outcome: Name of outcome variable (preserved in bake)
    """

    selected_features: List[str]
    ccm_scores: Dict[str, float]
    convergence_slopes: Dict[str, float]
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
