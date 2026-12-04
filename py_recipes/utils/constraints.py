"""
Statistical, structural, and time series constraints for genetic algorithm feature selection.

This module provides penalty functions for various constraints that can be
applied during feature selection to enforce domain requirements, statistical
validity, and production readiness.

Key Features:
- P-value constraints with proper FDR correction
- Time series-aware stability evaluation
- VIF (multicollinearity) constraints
- Effect size constraints
- Scale-aware multiplicative penalties
- Time series constraints for forecasting applications
- Information-theoretic constraints (entropy, mutual information)
- Interpretability constraints (naming patterns, coefficient bounds)
- Robustness constraints (outlier influence, distribution shift)
- Causal/fairness constraints (DAG ordering, protected attributes)

Constraint Categories:

1. Statistical Constraints:
   - p_value: Penalize features with high p-values
   - coef_stability: Penalize unstable coefficients across CV folds
   - vif: Penalize multicollinear features
   - effect_size: Penalize low effect sizes (Cohen's f²)
   - outcome_correlation: Penalize features with low correlation to outcome

2. Structural Constraints:
   - feature_groups: Enforce selection rules within feature groups
   - mutual_exclusion: Features that cannot be selected together
   - conditional_inclusion: If feature A is selected, B must also be selected

3. Original Robustness Constraints:
   - redundancy: Penalize highly correlated feature pairs
   - bootstrap_stability: Penalize features unstable across bootstrap samples
   - monotonicity: Penalize non-monotonic relationships with outcome

4. Time Series Constraints:
   - max_lag_depth: Limit how far back lagged features can look
   - stationarity: Penalize non-stationary features (ADF/KPSS tests)
   - forecast_horizon_alignment: Ensure features are available at prediction time

5. Information-Theoretic Constraints:
   - min_mutual_information: Penalize features with low MI with outcome
   - max_feature_entropy: Penalize high-entropy (noisy) features
   - conditional_independence: Penalize redundant feature pairs

6. Interpretability Constraints:
   - feature_name_patterns: Include/exclude features by regex patterns
   - coefficient_magnitude_bounds: Enforce coefficient bounds and sign constraints

7. Advanced Robustness Constraints:
   - outlier_influence: Penalize features sensitive to outliers (Cook's D)
   - distribution_shift_sensitivity: Penalize features with distribution drift (KS/PSI)
   - variance_stability: Penalize features with unstable variance across time
   - scale_sensitivity: Penalize features with scale-dependent coefficients

8. Causal/Fairness Constraints:
   - causal_ordering: Enforce DAG-based causal relationships
   - protected_attributes: Prevent use of sensitive/protected attributes

Usage Example:
    >>> from py_recipes.utils.constraints import ConstraintEvaluator
    >>> evaluator = ConstraintEvaluator(
    ...     data=train_data,
    ...     outcome_col='y',
    ...     model_spec=linear_reg(),
    ...     cv_type='timeseries',
    ...     penalty_scale=1.0
    ... )
    >>> constraints = {
    ...     'max_lag_depth': {'max_lag': 7},
    ...     'stationarity': {'method': 'adf', 'significance': 0.05},
    ...     'min_mutual_information': {'min': 0.01},
    ...     'protected_attributes': {'forbidden': ['race', 'gender']}
    ... }
    >>> penalty = evaluator.evaluate_constraints(features, constraints)
"""

import logging
import re
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.model_selection import KFold, TimeSeriesSplit
from statsmodels.stats.multitest import multipletests
from scipy.stats import pearsonr, spearmanr, kendalltau

# Set up logging for constraint evaluation
logger = logging.getLogger(__name__)

# Named constants for magic numbers (L3)
EXCLUSION_PENALTY_MULTIPLIER = 10.0
VIF_SOFT_PENALTY_RATE = 0.01
BOOTSTRAP_VIOLATION_RATE = 0.1
VIF_INFINITY_CAP = 1000.0


class ConstraintEvaluator:
    """
    Evaluate statistical constraints on feature subsets.

    This class computes penalty scores when feature subsets violate
    statistical constraints (p-values, stability, multicollinearity, etc.).

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Outcome column name
    model_spec : ModelSpec
        Model specification for constraint evaluation
    cv_type : str, default='timeseries'
        Type of CV to use for stability evaluation:
        - 'timeseries': TimeSeriesSplit (prevents temporal leakage)
        - 'kfold': Standard KFold (for non-time-series data)
    penalty_scale : float, default=1.0
        Base fitness scale for calibrating penalties. Penalties are computed
        as multiplicative factors relative to this scale.
    """

    # Narrowed exception types for penalty methods (H1)
    _PENALTY_EXCEPTIONS = (
        ValueError,
        RuntimeError,
        np.linalg.LinAlgError,
        ArithmeticError,
        KeyError,
    )

    def __init__(
        self,
        data: pd.DataFrame,
        outcome_col: str,
        model_spec,
        cv_type: str = "timeseries",
        penalty_scale: float = 1.0,
    ):
        self.data = data
        self.outcome_col = outcome_col
        self.model_spec = model_spec
        self.cv_type = cv_type
        self.penalty_scale = penalty_scale
        self._bootstrap_cache = {}  # M4: Bootstrap stability caching

    def _get_term_column(self, coeffs):
        """Get the column containing term/variable names from coefficients DataFrame."""
        for col in ["term", "variable", "feature"]:
            if col in coeffs.columns:
                return col
        raise ValueError(
            f"Expected 'term', 'variable', or 'feature' column in coefficients, "
            f"got: {list(coeffs.columns)}"
        )

    def evaluate_constraints(
        self,
        selected_features: List[str],
        constraints: Dict[str, Dict[str, Any]],
        relaxation_factor: float = 1.0,
    ) -> float:
        """
        Evaluate all constraints and return total penalty.

        Parameters
        ----------
        selected_features : List[str]
            Names of selected features
        constraints : Dict
            Dictionary of constraint specifications
        relaxation_factor : float, default=1.0
            Factor to scale constraint penalties (1.0 = full strength, 0.0 = no constraints)
            Values > 1.0 make constraints stricter, < 1.0 make them more lenient

        Returns
        -------
        penalty : float
            Total penalty (0 if no violations, positive otherwise)
        """
        if len(selected_features) == 0:
            return np.inf  # Empty feature set is invalid

        total_penalty = 0.0

        # P-value constraint
        if "p_value" in constraints:
            penalty = self.p_value_penalty(selected_features, constraints["p_value"])
            total_penalty += penalty * relaxation_factor

        # Coefficient stability constraint
        if "coef_stability" in constraints:
            penalty = self.stability_penalty(selected_features, constraints["coef_stability"])
            total_penalty += penalty * relaxation_factor

        # VIF constraint
        if "vif" in constraints:
            penalty = self.vif_penalty(selected_features, constraints["vif"])
            total_penalty += penalty * relaxation_factor

        # Effect size constraint
        if "effect_size" in constraints:
            penalty = self.effect_size_penalty(selected_features, constraints["effect_size"])
            total_penalty += penalty * relaxation_factor

        # Outcome correlation constraint
        if "outcome_correlation" in constraints:
            penalty = self.outcome_correlation_penalty(
                selected_features, constraints["outcome_correlation"]
            )
            total_penalty += penalty * relaxation_factor

        # Feature group constraint
        if "feature_groups" in constraints:
            penalty = self.feature_group_penalty(selected_features, constraints["feature_groups"])
            total_penalty += penalty * relaxation_factor

        # Mutual exclusion constraint
        if "mutual_exclusion" in constraints:
            penalty = self.mutual_exclusion_penalty(
                selected_features, constraints["mutual_exclusion"]
            )
            total_penalty += penalty * relaxation_factor

        # Conditional inclusion constraint
        if "conditional_inclusion" in constraints:
            penalty = self.conditional_inclusion_penalty(
                selected_features, constraints["conditional_inclusion"]
            )
            total_penalty += penalty * relaxation_factor

        # Redundancy constraint
        if "redundancy" in constraints:
            penalty = self.redundancy_penalty(selected_features, constraints["redundancy"])
            total_penalty += penalty * relaxation_factor

        # Bootstrap stability constraint
        if "bootstrap_stability" in constraints:
            penalty = self.bootstrap_stability_penalty(
                selected_features, constraints["bootstrap_stability"]
            )
            total_penalty += penalty * relaxation_factor

        # Monotonicity constraint
        if "monotonicity" in constraints:
            penalty = self.monotonicity_penalty(selected_features, constraints["monotonicity"])
            total_penalty += penalty * relaxation_factor

        # =====================================================================
        # Time Series Constraints
        # =====================================================================

        # Max lag depth constraint
        if "max_lag_depth" in constraints:
            penalty = self.max_lag_depth_penalty(selected_features, constraints["max_lag_depth"])
            total_penalty += penalty * relaxation_factor

        # Stationarity constraint
        if "stationarity" in constraints:
            penalty = self.stationarity_penalty(selected_features, constraints["stationarity"])
            total_penalty += penalty * relaxation_factor

        # Forecast horizon alignment constraint
        if "forecast_horizon_alignment" in constraints:
            penalty = self.forecast_horizon_alignment_penalty(
                selected_features, constraints["forecast_horizon_alignment"]
            )
            total_penalty += penalty * relaxation_factor

        # =====================================================================
        # Information-Theoretic Constraints
        # =====================================================================

        # Minimum mutual information constraint
        if "min_mutual_information" in constraints:
            penalty = self.min_mutual_information_penalty(
                selected_features, constraints["min_mutual_information"]
            )
            total_penalty += penalty * relaxation_factor

        # Maximum feature entropy constraint
        if "max_feature_entropy" in constraints:
            penalty = self.max_feature_entropy_penalty(
                selected_features, constraints["max_feature_entropy"]
            )
            total_penalty += penalty * relaxation_factor

        # Conditional independence constraint
        if "conditional_independence" in constraints:
            penalty = self.conditional_independence_penalty(
                selected_features, constraints["conditional_independence"]
            )
            total_penalty += penalty * relaxation_factor

        # =====================================================================
        # Interpretability Constraints
        # =====================================================================

        # Feature name patterns constraint
        if "feature_name_patterns" in constraints:
            penalty = self.feature_name_patterns_penalty(
                selected_features, constraints["feature_name_patterns"]
            )
            total_penalty += penalty * relaxation_factor

        # Coefficient magnitude bounds constraint
        if "coefficient_magnitude_bounds" in constraints:
            penalty = self.coefficient_magnitude_bounds_penalty(
                selected_features, constraints["coefficient_magnitude_bounds"]
            )
            total_penalty += penalty * relaxation_factor

        # =====================================================================
        # Robustness Constraints
        # =====================================================================

        # Outlier influence constraint
        if "outlier_influence" in constraints:
            penalty = self.outlier_influence_penalty(
                selected_features, constraints["outlier_influence"]
            )
            total_penalty += penalty * relaxation_factor

        # Distribution shift sensitivity constraint
        if "distribution_shift_sensitivity" in constraints:
            penalty = self.distribution_shift_sensitivity_penalty(
                selected_features, constraints["distribution_shift_sensitivity"]
            )
            total_penalty += penalty * relaxation_factor

        # Variance stability constraint
        if "variance_stability" in constraints:
            penalty = self.variance_stability_penalty(
                selected_features, constraints["variance_stability"]
            )
            total_penalty += penalty * relaxation_factor

        # Scale sensitivity constraint
        if "scale_sensitivity" in constraints:
            penalty = self.scale_sensitivity_penalty(
                selected_features, constraints["scale_sensitivity"]
            )
            total_penalty += penalty * relaxation_factor

        # =====================================================================
        # Causal/Fairness Constraints
        # =====================================================================

        # Causal ordering constraint
        if "causal_ordering" in constraints:
            penalty = self.causal_ordering_penalty(
                selected_features, constraints["causal_ordering"]
            )
            total_penalty += penalty * relaxation_factor

        # Protected attributes constraint
        if "protected_attributes" in constraints:
            penalty = self.protected_attributes_penalty(
                selected_features, constraints["protected_attributes"]
            )
            total_penalty += penalty * relaxation_factor

        return total_penalty

    # --- RL hooks: per-feature penalties + action mask (CP3) ---------------
    #
    # These methods are additive — they decompose the existing scalar
    # penalties into per-feature contributions for use by RL policies.
    # The original scalar methods (``p_value_penalty``, ``vif_penalty``,
    # ``evaluate_constraints``) are unchanged.

    def p_value_per_feature(
        self,
        selected_features: List[str],
        all_features: List[str],
        constraint: Dict[str, Any],
        relaxation_factor: float = 1.0,
    ) -> np.ndarray:
        """
        Per-feature decomposition of :meth:`p_value_penalty`.

        Each selected feature contributes its own per-feature penalty
        (count-style: ``0.1 * penalty_scale`` if it violates the
        threshold, else 0). Unselected features contribute 0.

        The vector is aligned with ``all_features`` and **sums** to the
        scalar penalty returned by :meth:`p_value_penalty` under the
        same constraint dict and the same selection.

        Note for the ``exclude_if_exceeded`` path: the scalar
        :meth:`p_value_penalty` returns one flat
        ``EXCLUSION_PENALTY_MULTIPLIER * penalty_scale`` regardless of
        violator count. This method splits that total evenly across
        violators so the **sum** still matches the scalar; callers that
        read the **max** of the vector on the exclusion path will see a
        smaller value than the scalar.
        """
        penalties = np.zeros(len(all_features), dtype=np.float32)
        if not selected_features:
            return penalties

        try:
            formula = f"{self.outcome_col} ~ {' + '.join(selected_features)}"
            fit = self.model_spec.fit(self.data, formula)
            _, coeffs, _ = fit.extract_outputs()
            if coeffs is None or len(coeffs) == 0 or "p_value" not in coeffs.columns:
                return penalties

            term_col = self._get_term_column(coeffs)
            non_intercept = coeffs[coeffs[term_col] != "Intercept"]
            term_to_p = dict(zip(non_intercept[term_col].values, non_intercept["p_value"].values))

            method = constraint.get("method", "fdr_bh")
            alpha = constraint["max"]

            # Decide which selected features are violators using the same
            # correction method as p_value_penalty.
            ordered_p = np.array([term_to_p.get(f, np.nan) for f in selected_features], dtype=float)
            valid_mask = np.isfinite(ordered_p)
            if not valid_mask.any():
                return penalties
            valid_features = [f for f, ok in zip(selected_features, valid_mask) if ok]
            valid_p = ordered_p[valid_mask]

            if method == "bonferroni":
                violators = valid_p > (alpha / len(valid_p))
            elif method == "fdr_bh":
                from statsmodels.stats.multitest import multipletests

                reject, _, _, _ = multipletests(valid_p, alpha=alpha, method="fdr_bh")
                violators = ~reject
            else:
                violators = valid_p > alpha

            if constraint.get("exclude_if_exceeded", False):
                if violators.any():
                    # Spread the exclusion penalty across violators so the
                    # sum still equals the scalar penalty.
                    per = (EXCLUSION_PENALTY_MULTIPLIER * self.penalty_scale) / int(violators.sum())
                else:
                    per = 0.0
            else:
                per = 0.1 * self.penalty_scale

            for feat, is_v in zip(valid_features, violators):
                if is_v:
                    idx = all_features.index(feat)
                    penalties[idx] = per * relaxation_factor
            return penalties
        except self._PENALTY_EXCEPTIONS as exc:
            logger.error(f"p_value_per_feature failed: {exc}")
            return penalties

    def vif_per_feature(
        self,
        selected_features: List[str],
        all_features: List[str],
        constraint: Dict[str, Any],
        relaxation_factor: float = 1.0,
    ) -> np.ndarray:
        """
        Per-feature decomposition of :meth:`vif_penalty`.

        Each selected feature gets its own
        ``max(0, vif_i - threshold) * VIF_SOFT_PENALTY_RATE * penalty_scale``
        contribution. Unselected features contribute 0.

        Note: :meth:`vif_penalty` aggregates with **max** rather than sum,
        so the **max** of this vector (not the sum) matches the scalar
        penalty for the soft-penalty path.
        """
        penalties = np.zeros(len(all_features), dtype=np.float32)
        if len(selected_features) < 2:
            return penalties

        try:
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            from statsmodels.tools import add_constant

            X_numeric = self.data[selected_features].select_dtypes(include=[np.number])
            if X_numeric.shape[1] < 2 or not np.isfinite(X_numeric.values).all():
                return penalties

            has_constant = any(
                np.all(X_numeric[col].values == X_numeric[col].values[0])
                for col in X_numeric.columns
            )
            if has_constant:
                X = X_numeric.values
                start = 0
            else:
                X = add_constant(X_numeric.values)
                start = 1

            threshold = constraint["max"]
            exclude = constraint.get("exclude_if_exceeded", False)

            for col_idx, feat in enumerate(X_numeric.columns, start=start):
                try:
                    vif = variance_inflation_factor(X, col_idx)
                    vif = vif if np.isfinite(vif) else VIF_INFINITY_CAP
                except (np.linalg.LinAlgError, ValueError, RuntimeError, ArithmeticError):
                    vif = VIF_INFINITY_CAP

                if exclude:
                    contrib = (
                        EXCLUSION_PENALTY_MULTIPLIER * self.penalty_scale
                        if vif > threshold
                        else 0.0
                    )
                else:
                    excess = max(0.0, min(vif - threshold, 100.0))
                    contrib = excess * VIF_SOFT_PENALTY_RATE * self.penalty_scale

                idx = all_features.index(feat)
                penalties[idx] = contrib * relaxation_factor
            return penalties
        except self._PENALTY_EXCEPTIONS as exc:
            logger.error(f"vif_per_feature failed: {exc}")
            return penalties

    def evaluate_constraints_per_feature(
        self,
        selected_features: List[str],
        all_features: List[str],
        constraints: Dict[str, Dict[str, Any]],
        relaxation_factor: float = 1.0,
    ) -> Dict[str, np.ndarray]:
        """
        Aggregate per-feature penalty vectors for every constraint that
        has a per-feature decomposition (currently ``p_value`` and
        ``vif``).

        Returns
        -------
        dict
            Mapping ``constraint_name -> np.ndarray`` of shape
            ``(len(all_features),)``. Constraints without a per-feature
            decomposition are omitted from the dict.
        """
        out: Dict[str, np.ndarray] = {}
        if "p_value" in constraints:
            out["p_value"] = self.p_value_per_feature(
                selected_features, all_features, constraints["p_value"], relaxation_factor
            )
        if "vif" in constraints:
            out["vif"] = self.vif_per_feature(
                selected_features, all_features, constraints["vif"], relaxation_factor
            )
        return out

    def p_value_penalty(self, selected_features: List[str], constraint: Dict[str, Any]) -> float:
        """
        Penalize if features have p-value > threshold.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - max: Maximum allowed p-value (alpha)
            - method: Multiple testing correction ('fdr_bh', 'bonferroni', 'none')
              Defaults to 'fdr_bh' (Benjamini-Hochberg FDR) which controls
              false discovery rate and is less conservative than Bonferroni.
            - exclude_if_exceeded: If True, apply very heavy penalty when any
              feature exceeds threshold (effectively excludes the feature set)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware, proportional to penalty_scale)

        Notes
        -----
        FDR correction is applied correctly using the reject array from
        multipletests(), not by comparing corrected p-values to alpha again.

        Examples
        --------
        >>> # Soft penalty (default) - gradual penalty per violation
        >>> constraint = {'max': 0.05, 'method': 'fdr_bh'}

        >>> # Hard constraint - effectively exclude feature sets with any violation
        >>> constraint = {'max': 0.05, 'method': 'fdr_bh', 'exclude_if_exceeded': True}
        """
        try:
            # Build formula and fit model
            formula = f"{self.outcome_col} ~ {' + '.join(selected_features)}"
            fit = self.model_spec.fit(self.data, formula)

            # Extract coefficients
            _, coeffs, _ = fit.extract_outputs()

            if coeffs is None or len(coeffs) == 0:
                logger.debug("p_value_penalty: No coefficients available")
                return 0.0  # Model doesn't provide p-values

            # Check if p-values are available
            if "p_value" not in coeffs.columns:
                logger.debug("p_value_penalty: p_value column not in coefficients")
                return 0.0  # Model doesn't support p-values

            # Determine term column name
            term_col = self._get_term_column(coeffs)

            # Get p-values (exclude intercept)
            p_values = coeffs[coeffs[term_col] != "Intercept"]["p_value"].values

            # Handle NaN p-values
            valid_mask = np.isfinite(p_values)
            if not np.any(valid_mask):
                logger.debug("p_value_penalty: All p-values are NaN")
                return 0.0
            p_values = p_values[valid_mask]

            # Apply multiple testing correction (M5: default changed to fdr_bh)
            method = constraint.get("method", "fdr_bh")
            alpha = constraint["max"]

            if method == "bonferroni":
                # Bonferroni: compare each p-value to alpha/n
                alpha_corrected = alpha / len(p_values)
                violations = np.sum(p_values > alpha_corrected)
            elif method == "fdr_bh":
                # FDR (Benjamini-Hochberg): use the reject array directly
                # This is the CORRECT way - do NOT compare corrected p-values to alpha again
                reject, _, _, _ = multipletests(p_values, alpha=alpha, method="fdr_bh")
                # Count features that are NOT rejected (i.e., not significant)
                violations = np.sum(~reject)
            else:  # 'none'
                violations = np.sum(p_values > alpha)

            # Check penalty type
            if constraint.get("exclude_if_exceeded", False):
                # Very heavy penalty (effectively exclude)
                if violations > 0:
                    penalty = EXCLUSION_PENALTY_MULTIPLIER * self.penalty_scale
                else:
                    penalty = 0.0
            else:
                # Scale-aware penalty: proportional to fitness scale
                # Each violation reduces fitness by ~10% of the scale
                penalty = violations * 0.1 * self.penalty_scale

            logger.debug(
                f"p_value_penalty: {violations} violations out of {len(p_values)} features, "
                f"penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"p_value_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def stability_penalty(self, selected_features: List[str], constraint: Dict[str, Any]) -> float:
        """
        Penalize if coefficients are unstable across CV folds.

        IMPORTANT: For time series data, uses TimeSeriesSplit to prevent
        data leakage from future observations.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - min: Minimum stability score [0, 1]
            - method: 'correlation' (Pearson r across folds) or 'cv' (coefficient of variation)
            - cv_folds: Number of CV folds (default: 5)
            - cv_type: Override cv_type for this constraint (optional)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            cv_folds = constraint.get("cv_folds", 5)
            method = constraint.get("method", "correlation")
            min_stability = constraint["min"]
            # Allow constraint-level override, otherwise use evaluator's cv_type
            cv_type = constraint.get("cv_type", self.cv_type)

            formula = f"{self.outcome_col} ~ {' + '.join(selected_features)}"

            # Choose appropriate CV splitter to prevent data leakage
            if cv_type == "timeseries":
                # Use TimeSeriesSplit to respect temporal order
                cv_splitter = TimeSeriesSplit(n_splits=cv_folds)
            else:
                # Standard KFold for non-time-series data
                cv_splitter = KFold(n_splits=cv_folds, shuffle=True, random_state=42)

            # Collect coefficients across folds
            coef_matrix = []  # rows=folds, cols=features

            for train_idx, _ in cv_splitter.split(self.data):
                train_data = self.data.iloc[train_idx]

                # Fit model on fold
                fit = self.model_spec.fit(train_data, formula)

                # Extract coefficients
                _, coeffs, _ = fit.extract_outputs()

                if coeffs is None or len(coeffs) == 0:
                    logger.debug("stability_penalty: No coefficients available")
                    return 0.0  # Model doesn't provide coefficients

                # Determine column names
                term_col = self._get_term_column(coeffs)
                coef_col = "estimate" if "estimate" in coeffs.columns else "coefficient"

                # Get coefficient values (exclude intercept)
                coef_values = coeffs[coeffs[term_col] != "Intercept"][coef_col].values
                coef_matrix.append(coef_values)

            coef_matrix = np.array(coef_matrix)  # shape: (cv_folds, n_features)

            # Compute stability
            if method == "correlation":
                # Pearson correlation between each pair of folds, then average
                correlations = []
                for i in range(len(coef_matrix)):
                    for j in range(i + 1, len(coef_matrix)):
                        # Handle case where coefficients are constant
                        if np.std(coef_matrix[i]) == 0 or np.std(coef_matrix[j]) == 0:
                            correlations.append(0.0)
                        else:
                            r = np.corrcoef(coef_matrix[i], coef_matrix[j])[0, 1]
                            if np.isfinite(r):
                                correlations.append(r)
                            else:
                                correlations.append(0.0)

                stability = np.mean(correlations) if correlations else 0.0

            elif method == "cv":
                # Coefficient of variation (std/mean) per feature, then average
                # Lower CV = more stable
                cv_scores = np.std(coef_matrix, axis=0) / (
                    np.abs(np.mean(coef_matrix, axis=0)) + 1e-10
                )
                # Invert so higher = more stable
                stability = 1.0 / (1.0 + np.mean(cv_scores))

            else:
                raise ValueError(f"Unknown stability method: {method}")

            # Scale-aware penalty: proportional to fitness scale
            if stability < min_stability:
                # Penalty proportional to how far below threshold
                penalty = (min_stability - stability) * 0.2 * self.penalty_scale
            else:
                penalty = 0.0

            logger.debug(
                f"stability_penalty: stability={stability:.4f}, min_stability={min_stability}, "
                f"penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"stability_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def vif_penalty(self, selected_features: List[str], constraint: Dict[str, Any]) -> float:
        """
        Penalize if VIF (multicollinearity) exceeds threshold.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - max: Maximum allowed VIF
            - exclude_if_exceeded: If True, use very heavy penalty (effectively exclude)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            # L4: Lazy import of statsmodels VIF
            from statsmodels.stats.outliers_influence import variance_inflation_factor
            from statsmodels.tools import add_constant

            if len(selected_features) < 2:
                return 0.0  # VIF requires at least 2 features

            # Get feature matrix (numeric only)
            X_numeric = self.data[selected_features].select_dtypes(include=[np.number])
            if X_numeric.shape[1] < 2:
                return 0.0

            # Check for constant columns or non-numeric data
            if not np.isfinite(X_numeric.values).all():
                logger.debug("vif_penalty: Non-finite values in feature matrix")
                return 0.0

            # C3: Add intercept column for proper VIF computation
            # Check if X already has a constant column
            has_constant = any(
                np.all(X_numeric[col].values == X_numeric[col].values[0])
                for col in X_numeric.columns
            )

            if has_constant:
                X_with_const = X_numeric.values
                start_idx = 0
            else:
                X_with_const = add_constant(X_numeric.values)
                start_idx = 1  # Skip the added constant column

            # Compute VIF for each feature
            vif_scores = []
            for i in range(start_idx, X_with_const.shape[1]):
                try:
                    vif = variance_inflation_factor(X_with_const, i)
                    if np.isfinite(vif):
                        vif_scores.append(vif)
                    else:
                        # Infinite VIF indicates perfect multicollinearity
                        vif_scores.append(VIF_INFINITY_CAP)
                except np.linalg.LinAlgError:
                    # Singular/near-singular matrix
                    logger.debug(f"vif_penalty: LinAlgError for feature index {i}")
                    vif_scores.append(VIF_INFINITY_CAP)
                except (ValueError, RuntimeError, ArithmeticError):
                    # VIF computation failed
                    vif_scores.append(VIF_INFINITY_CAP)

            if len(vif_scores) == 0:
                return 0.0

            max_vif = np.max(vif_scores)
            threshold = constraint["max"]

            # Check penalty type
            if constraint.get("exclude_if_exceeded", False):
                # Very heavy penalty (effectively exclude)
                if max_vif > threshold:
                    penalty = EXCLUSION_PENALTY_MULTIPLIER * self.penalty_scale
                else:
                    penalty = 0.0
            else:
                # Soft penalty proportional to VIF excess (capped)
                if max_vif > threshold:
                    # Cap the excess to prevent extreme penalties
                    excess = min(max_vif - threshold, 100.0)
                    penalty = excess * VIF_SOFT_PENALTY_RATE * self.penalty_scale
                else:
                    penalty = 0.0

            logger.debug(
                f"vif_penalty: max_vif={max_vif:.2f}, threshold={threshold}, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"vif_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def effect_size_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if effect size is below threshold.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - min: Minimum effect size (Cohen's f²)
                - 0.02 = small effect (default)
                - 0.15 = medium effect
                - 0.35 = large effect
            - method: 'cohens_f2' (for regression)
            - thresholds: Dict with 'small', 'medium', 'large' keys (optional)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            method = constraint.get("method", "cohens_f2")

            if method != "cohens_f2":
                raise ValueError(f"Effect size method '{method}' not implemented")

            # Fit full model
            formula_full = f"{self.outcome_col} ~ {' + '.join(selected_features)}"
            fit_full = self.model_spec.fit(self.data, formula_full)

            # Get R² for full model
            _, _, stats_full = fit_full.extract_outputs()
            if stats_full is None or "r_squared" not in stats_full.columns:
                logger.debug("effect_size_penalty: R² not available")
                return 0.0  # Can't compute effect size without R²

            r2_full = stats_full["r_squared"].iloc[0]

            # Fit null model (intercept only)
            formula_null = f"{self.outcome_col} ~ 1"
            fit_null = self.model_spec.fit(self.data, formula_null)
            _, _, stats_null = fit_null.extract_outputs()

            r2_null = stats_null["r_squared"].iloc[0] if stats_null is not None else 0.0

            # Cohen's f² = (R²_full - R²_null) / (1 - R²_full)
            if r2_full >= 0.9999:
                f2 = 100.0  # Cap at high value for near-perfect fit
            elif r2_full <= r2_null:
                f2 = 0.0  # Model is no better than null
            else:
                f2 = (r2_full - r2_null) / (1.0 - r2_full)
                # Cap to prevent extreme values
                f2 = min(f2, 100.0)

            min_effect = constraint["min"]

            # Scale-aware penalty
            if f2 < min_effect:
                penalty = (min_effect - f2) * 0.15 * self.penalty_scale
            else:
                penalty = 0.0

            logger.debug(
                f"effect_size_penalty: f²={f2:.4f}, min_effect={min_effect}, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"effect_size_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def outcome_correlation_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if features have low correlation with outcome.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - min: Minimum absolute correlation
            - method: 'pearson', 'spearman', or 'kendall'

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            method = constraint.get("method", "pearson")
            min_corr = constraint["min"]

            y = self.data[self.outcome_col].values
            violations = 0

            for feature in selected_features:
                x = self.data[feature].values

                # Compute correlation
                try:
                    if method == "pearson":
                        corr, _ = pearsonr(x, y)
                    elif method == "spearman":
                        corr, _ = spearmanr(x, y)
                    elif method == "kendall":
                        corr, _ = kendalltau(x, y)
                    else:
                        raise ValueError(f"Unknown correlation method: {method}")

                    # Handle NaN correlations
                    if not np.isfinite(corr):
                        corr = 0.0

                    # Check if below threshold
                    if abs(corr) < min_corr:
                        violations += 1
                except Exception:
                    # If correlation computation fails, count as violation
                    violations += 1

            # Scale-aware penalty
            penalty = violations * 0.05 * self.penalty_scale

            logger.debug(
                f"outcome_correlation_penalty: {violations} violations, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"outcome_correlation_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def feature_group_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if feature group selection rules are violated.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - groups: Dict[str, List[str]] - mapping of group name to feature names
            - min_per_group: Dict[str, int] or int - minimum features per group
            - max_per_group: Dict[str, int] or int - maximum features per group

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> constraint = {
        ...     'groups': {'financial': ['x1', 'x2'], 'demographic': ['x3', 'x4', 'x5']},
        ...     'min_per_group': {'financial': 1, 'demographic': 2},
        ...     'max_per_group': 3
        ... }
        """
        try:
            groups = constraint.get("groups", {})
            min_per_group = constraint.get("min_per_group", {})
            max_per_group = constraint.get("max_per_group", {})

            selected_set = set(selected_features)
            violations = 0

            for group_name, group_features in groups.items():
                # Count selected features in this group
                count = len(selected_set.intersection(group_features))

                # Check minimum constraint
                min_required = (
                    min_per_group.get(group_name, 0)
                    if isinstance(min_per_group, dict)
                    else min_per_group
                )
                if count < min_required:
                    violations += min_required - count

                # Check maximum constraint
                max_allowed = (
                    max_per_group.get(group_name, len(group_features))
                    if isinstance(max_per_group, dict)
                    else max_per_group
                )
                if count > max_allowed:
                    violations += count - max_allowed

            penalty = violations * 0.1 * self.penalty_scale

            logger.debug(f"feature_group_penalty: {violations} violations, penalty={penalty:.4f}")

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"feature_group_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def mutual_exclusion_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if mutually exclusive features are selected together.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - pairs: List[Tuple[str, str]] or List[List[str]] - mutually exclusive pairs/groups

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> constraint = {
        ...     'pairs': [('log_price', 'price'), ('feature_a', 'feature_b', 'feature_c')]
        ... }
        """
        try:
            pairs = constraint.get("pairs", [])
            selected_set = set(selected_features)
            violations = 0

            for group in pairs:
                # Count how many from this group are selected
                count = len(selected_set.intersection(group))
                # Only one (or zero) should be selected
                if count > 1:
                    violations += count - 1

            # Heavy penalty for mutual exclusion violations
            penalty = violations * 0.2 * self.penalty_scale

            logger.debug(
                f"mutual_exclusion_penalty: {violations} violations, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"mutual_exclusion_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def conditional_inclusion_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if conditional inclusion rules are violated.

        If feature A is selected, feature B must also be selected.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - rules: List[Tuple[str, str]] or Dict[str, List[str]]
              - As tuples: [(A, B), ...] means if A then B
              - As dict: {A: [B, C], ...} means if A then B and C

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> constraint = {
        ...     'rules': {'interaction_ab': ['feature_a', 'feature_b']}
        ... }
        """
        try:
            rules = constraint.get("rules", {})
            selected_set = set(selected_features)
            violations = 0

            if isinstance(rules, dict):
                for antecedent, consequents in rules.items():
                    if antecedent in selected_set:
                        # Check if all consequents are also selected
                        for c in consequents:
                            if c not in selected_set:
                                violations += 1
            elif isinstance(rules, list):
                for rule in rules:
                    if len(rule) >= 2:
                        antecedent = rule[0]
                        consequent = rule[1]
                        if antecedent in selected_set and consequent not in selected_set:
                            violations += 1

            penalty = violations * 0.15 * self.penalty_scale

            logger.debug(
                f"conditional_inclusion_penalty: {violations} violations, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"conditional_inclusion_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def redundancy_penalty(self, selected_features: List[str], constraint: Dict[str, Any]) -> float:
        """
        Penalize highly correlated (redundant) feature pairs.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - max_correlation: float - maximum allowed pairwise correlation
            - method: 'pearson', 'spearman', or 'kendall' (default: 'pearson')

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            if len(selected_features) < 2:
                return 0.0

            max_corr = constraint.get("max_correlation", 0.9)
            method = constraint.get("method", "pearson")

            violations = 0

            # Check all pairs
            for i in range(len(selected_features)):
                for j in range(i + 1, len(selected_features)):
                    try:
                        x = self.data[selected_features[i]].values
                        y = self.data[selected_features[j]].values

                        if method == "pearson":
                            corr, _ = pearsonr(x, y)
                        elif method == "spearman":
                            corr, _ = spearmanr(x, y)
                        elif method == "kendall":
                            corr, _ = kendalltau(x, y)
                        else:
                            corr, _ = pearsonr(x, y)

                        if np.isfinite(corr) and abs(corr) > max_corr:
                            violations += 1
                    except Exception:
                        pass  # Skip pairs that can't be computed

            penalty = violations * 0.08 * self.penalty_scale

            logger.debug(f"redundancy_penalty: {violations} violations, penalty={penalty:.4f}")

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"redundancy_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def bootstrap_stability_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if features are not stable across bootstrap samples.

        This evaluates whether the selected features would be consistently
        selected across different bootstrap samples of the data.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - min_selection_rate: float - minimum rate a feature should be selected
              across bootstrap samples (default: 0.7 = 70%)
            - n_bootstrap: int - number of bootstrap samples (default: 20)
            - sample_fraction: float - fraction of data per bootstrap (default: 0.8)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Notes
        -----
        This is computationally expensive due to multiple model fits.
        Use sparingly or with small n_bootstrap.
        """
        try:
            if len(selected_features) == 0:
                return np.inf

            # M4: Check cache first
            cache_key = frozenset(selected_features)
            if cache_key in self._bootstrap_cache:
                return self._bootstrap_cache[cache_key]

            min_rate = constraint.get("min_selection_rate", 0.7)
            n_bootstrap = constraint.get("n_bootstrap", 20)
            sample_fraction = constraint.get("sample_fraction", 0.8)

            n_samples = len(self.data)
            sample_size = int(n_samples * sample_fraction)

            # Track selection frequency
            selection_counts = {f: 0 for f in selected_features}

            formula = f"{self.outcome_col} ~ {' + '.join(selected_features)}"

            # L1: Configurable seed
            seed = constraint.get("random_state", constraint.get("seed", 42))
            rng = np.random.default_rng(seed)

            for _ in range(n_bootstrap):
                # Bootstrap sample
                indices = rng.choice(n_samples, size=sample_size, replace=True)
                boot_data = self.data.iloc[indices].reset_index(drop=True)

                try:
                    # Fit model
                    fit = self.model_spec.fit(boot_data, formula)
                    _, coeffs, _ = fit.extract_outputs()

                    if coeffs is not None and "p_value" in coeffs.columns:
                        # Determine term column name
                        term_col = self._get_term_column(coeffs)

                        # Features with p < 0.05 are considered "selected"
                        significant = coeffs[
                            (coeffs[term_col] != "Intercept") & (coeffs["p_value"] < 0.05)
                        ][term_col].tolist()

                        for f in significant:
                            if f in selection_counts:
                                selection_counts[f] += 1
                    else:
                        # If no p-values, assume all selected features contribute
                        for f in selected_features:
                            selection_counts[f] += 1

                except (ValueError, RuntimeError, np.linalg.LinAlgError, ArithmeticError, KeyError):
                    # If fit fails, give partial credit
                    for f in selected_features:
                        selection_counts[f] += 0.5

            # Count violations
            violations = 0
            for feature, count in selection_counts.items():
                rate = count / n_bootstrap
                if rate < min_rate:
                    violations += 1

            penalty = violations * BOOTSTRAP_VIOLATION_RATE * self.penalty_scale

            logger.debug(
                f"bootstrap_stability_penalty: {violations} violations, penalty={penalty:.4f}"
            )

            # M4: Cache the result
            self._bootstrap_cache[cache_key] = penalty

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"bootstrap_stability_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def monotonicity_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if features don't have monotonic relationship with outcome.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - direction: Dict[str, str] - expected direction per feature
              ('positive', 'negative', or 'any')
            - min_correlation: float - minimum Spearman correlation magnitude
              to consider monotonic (default: 0.1)
            - exclude_if_exceeded: bool - if True, apply very heavy penalty
              when any feature violates monotonicity (default: False)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> # Soft constraint (default)
        >>> constraint = {
        ...     'direction': {'age': 'positive', 'discount': 'negative'},
        ...     'min_correlation': 0.1
        ... }

        >>> # Hard constraint - exclude feature sets with violations
        >>> constraint = {
        ...     'direction': {'price': 'positive'},
        ...     'exclude_if_exceeded': True
        ... }
        """
        try:
            direction = constraint.get("direction", {})
            min_corr = constraint.get("min_correlation", 0.1)

            y = self.data[self.outcome_col].values
            violations = 0

            for feature in selected_features:
                expected = direction.get(feature, "any")
                if expected == "any":
                    continue

                x = self.data[feature].values

                try:
                    corr, _ = spearmanr(x, y)

                    if not np.isfinite(corr):
                        violations += 1
                        continue

                    if expected == "positive" and corr < min_corr:
                        violations += 1
                    elif expected == "negative" and corr > -min_corr:
                        violations += 1
                except Exception:
                    violations += 1

            # Check penalty type
            if constraint.get("exclude_if_exceeded", False):
                # Very heavy penalty (effectively exclude)
                if violations > 0:
                    penalty = EXCLUSION_PENALTY_MULTIPLIER * self.penalty_scale
                else:
                    penalty = 0.0
            else:
                penalty = violations * 0.12 * self.penalty_scale

            logger.debug(f"monotonicity_penalty: {violations} violations, penalty={penalty:.4f}")

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"monotonicity_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    # =========================================================================
    # Time Series Constraints
    # =========================================================================

    def max_lag_depth_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features with lag depth exceeding the maximum allowed.

        This constraint helps prevent using stale information by limiting
        how far back lagged features can look.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - max_lag: int - Maximum allowed lag depth (default: 10)
            - pattern: str - Regex pattern to extract lag value from feature name
              (default: r'_lag_?(\\d+)' matches 'price_lag_5', 'price_lag5', etc.)
            - patterns: List[str] - Multiple patterns to try (alternative to pattern)
            - exclude_if_exceeded: bool - if True, apply very heavy penalty
              when any feature exceeds max lag (default: False)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> # Soft constraint (default)
        >>> constraint = {
        ...     'max_lag': 7,
        ...     'pattern': r'_lag_?(\\d+)'
        ... }
        >>> # Features like 'price_lag_10' would be penalized (10 > 7)

        >>> # Hard constraint - exclude feature sets with excessive lags
        >>> constraint = {
        ...     'max_lag': 7,
        ...     'exclude_if_exceeded': True
        ... }

        >>> # Multiple naming conventions
        >>> constraint = {
        ...     'max_lag': 14,
        ...     'patterns': [r'_lag_?(\\d+)', r'_t-?(\\d+)', r'_L(\\d+)']
        ... }
        """
        try:
            max_lag = constraint.get("max_lag", 10)

            # Support single pattern or multiple patterns
            patterns = constraint.get("patterns", None)
            if patterns is None:
                single_pattern = constraint.get("pattern", r"_lag_?(\d+)")
                patterns = [single_pattern]

            violations = 0
            violation_details = []

            for feature in selected_features:
                lag_value = None

                # Try each pattern
                for pattern in patterns:
                    try:
                        match = re.search(pattern, feature, re.IGNORECASE)
                        if match:
                            lag_value = int(match.group(1))
                            break
                    except (IndexError, ValueError, re.error):
                        continue

                # Check if lag exceeds maximum
                if lag_value is not None and lag_value > max_lag:
                    violations += 1
                    violation_details.append(f"{feature}(lag={lag_value})")

            # Check penalty type
            if constraint.get("exclude_if_exceeded", False):
                # Very heavy penalty (effectively exclude)
                if violations > 0:
                    penalty = EXCLUSION_PENALTY_MULTIPLIER * self.penalty_scale
                else:
                    penalty = 0.0
            else:
                penalty = violations * 0.1 * self.penalty_scale

            if violation_details:
                logger.debug(
                    f"max_lag_depth_penalty: {violations} violations "
                    f"[{', '.join(violation_details)}], penalty={penalty:.4f}"
                )
            else:
                logger.debug(f"max_lag_depth_penalty: no violations")

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"max_lag_depth_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def stationarity_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize non-stationary features based on statistical tests.

        Stationary features have constant statistical properties over time,
        making them more reliable for forecasting models.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - method: str - Test method ('adf', 'kpss', 'both')
              - 'adf': Augmented Dickey-Fuller test (null: non-stationary)
              - 'kpss': KPSS test (null: stationary)
              - 'both': Both tests must agree on stationarity
            - significance: float - Significance level (default: 0.05)
            - max_lags: int or None - Maximum lags for ADF test (default: None = auto)
            - exclude_if_exceeded: bool - if True, apply very heavy penalty
              when any feature is non-stationary (default: False)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Notes
        -----
        - ADF test: p < significance → stationary (reject null of unit root)
        - KPSS test: p > significance → stationary (fail to reject null)
        - Short series (<20 observations) are skipped to avoid unreliable tests

        Examples
        --------
        >>> # Soft constraint (default)
        >>> constraint = {
        ...     'method': 'adf',
        ...     'significance': 0.05
        ... }

        >>> # Hard constraint - exclude feature sets with non-stationary features
        >>> constraint = {
        ...     'method': 'both',
        ...     'significance': 0.05,
        ...     'exclude_if_exceeded': True
        ... }
        """
        try:
            from statsmodels.tsa.stattools import adfuller, kpss

            method = constraint.get("method", "adf").lower()
            significance = constraint.get("significance", 0.05)
            max_lags = constraint.get("max_lags", None)

            violations = 0
            min_samples = 20  # Minimum for reliable stationarity tests

            for feature in selected_features:
                if feature not in self.data.columns:
                    continue

                series = self.data[feature].dropna().values

                # Skip if series too short
                if len(series) < min_samples:
                    logger.debug(
                        f"stationarity_penalty: skipping {feature} "
                        f"(only {len(series)} observations)"
                    )
                    continue

                is_stationary = True

                try:
                    if method in ("adf", "both"):
                        # ADF test: null hypothesis is unit root (non-stationary)
                        # Reject null (p < alpha) → stationary
                        adf_result = adfuller(series, maxlag=max_lags, autolag="AIC")
                        adf_pvalue = adf_result[1]
                        adf_stationary = adf_pvalue < significance

                        if method == "adf":
                            is_stationary = adf_stationary
                        else:
                            is_stationary = adf_stationary

                    if method in ("kpss", "both"):
                        # KPSS test: null hypothesis is stationary
                        # Fail to reject (p > alpha) → stationary
                        # Note: kpss returns (stat, pvalue, lags, critical_values)
                        kpss_result = kpss(series, regression="c", nlags="auto")
                        kpss_pvalue = kpss_result[1]
                        kpss_stationary = kpss_pvalue > significance

                        if method == "kpss":
                            is_stationary = kpss_stationary
                        elif method == "both":
                            # Both tests must agree
                            is_stationary = adf_stationary and kpss_stationary

                    if not is_stationary:
                        violations += 1
                        logger.debug(f"stationarity_penalty: {feature} is non-stationary")

                except Exception as e:
                    # If test fails, don't penalize (could be data issue)
                    logger.debug(f"stationarity_penalty: test failed for {feature}: {e}")
                    continue

            # Check penalty type
            if constraint.get("exclude_if_exceeded", False):
                # Very heavy penalty (effectively exclude)
                if violations > 0:
                    penalty = EXCLUSION_PENALTY_MULTIPLIER * self.penalty_scale
                else:
                    penalty = 0.0
            else:
                penalty = violations * 0.08 * self.penalty_scale

            logger.debug(
                f"stationarity_penalty: {violations} non-stationary features, "
                f"penalty={penalty:.4f}"
            )

            return penalty

        except ImportError:
            logger.warning("stationarity_penalty requires statsmodels")
            return 0.0
        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"stationarity_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def forecast_horizon_alignment_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features that won't be available at prediction time.

        For production forecasting, features must be available when predictions
        are made. This constraint ensures features with publication delays
        don't exceed the forecast horizon.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - horizon: int - Forecast horizon (how many periods ahead)
            - availability_map: Dict[str, int] - {feature: delay} where delay
              is how many periods after the event the feature becomes available.
              Features not in map are assumed immediately available (delay=0).
            - default_delay: int - Default delay for unmapped features (default: 0)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware). Heavy penalty as this is production-critical.

        Examples
        --------
        >>> constraint = {
        ...     'horizon': 7,  # 7-day ahead forecast
        ...     'availability_map': {
        ...         'gdp': 30,           # GDP released 30 days after quarter end
        ...         'earnings': 45,      # Earnings reports delayed 45 days
        ...         'daily_sales': 1,    # Available next day
        ...         'weather_forecast': 0  # Available immediately
        ...     }
        ... }
        >>> # Features with delay > horizon (7) will be penalized

        Notes
        -----
        This is a critical constraint for production systems. A feature that
        won't be available when you need to make predictions is useless,
        regardless of its predictive power in backtests.
        """
        try:
            horizon = constraint.get("horizon", 1)
            availability_map = constraint.get("availability_map", {})
            default_delay = constraint.get("default_delay", 0)

            violations = 0
            violation_details = []

            for feature in selected_features:
                # Get delay for this feature
                delay = availability_map.get(feature, default_delay)

                # Check if feature will be available at prediction time
                # delay <= horizon means feature is available
                # delay > horizon means feature won't be ready
                if delay > horizon:
                    violations += 1
                    violation_details.append(f"{feature}(delay={delay}>horizon={horizon})")

            # Heavy penalty - this is a hard constraint for production
            penalty = violations * 0.25 * self.penalty_scale

            if violation_details:
                logger.debug(
                    f"forecast_horizon_alignment_penalty: {violations} violations "
                    f"[{', '.join(violation_details)}], penalty={penalty:.4f}"
                )
            else:
                logger.debug("forecast_horizon_alignment_penalty: all features available")

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"forecast_horizon_alignment_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    # =========================================================================
    # Information-Theoretic Constraints
    # =========================================================================

    def min_mutual_information_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features with low mutual information with the outcome.

        Mutual information measures the dependency between a feature and the
        outcome. Features with low MI contribute little predictive power.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - min: float - Minimum required MI score (default: 0.01)
            - n_neighbors: int - Number of neighbors for MI estimation (default: 3)
            - discrete_outcome: bool - Whether outcome is discrete (default: False)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Notes
        -----
        Uses sklearn's mutual_info_regression or mutual_info_classif depending
        on the outcome type. MI scores are non-negative; higher values indicate
        stronger dependency.

        Examples
        --------
        >>> constraint = {
        ...     'min': 0.05,
        ...     'n_neighbors': 5
        ... }
        """
        try:
            from sklearn.feature_selection import mutual_info_regression, mutual_info_classif

            min_mi = constraint.get("min", 0.01)
            n_neighbors = constraint.get("n_neighbors", 3)
            discrete_outcome = constraint.get("discrete_outcome", False)

            if len(selected_features) == 0:
                return 0.0

            # Get valid features that exist in data
            valid_features = [f for f in selected_features if f in self.data.columns]
            if len(valid_features) == 0:
                return 0.0

            # Prepare data
            X = self.data[valid_features].values
            y = self.data[self.outcome_col].values

            # Handle missing values
            mask = ~np.isnan(y)
            for col in range(X.shape[1]):
                mask &= ~np.isnan(X[:, col])

            X_clean = X[mask]
            y_clean = y[mask]

            if len(X_clean) < n_neighbors + 1:
                logger.debug("min_mutual_information_penalty: insufficient data")
                return 0.0

            # Calculate mutual information
            if discrete_outcome:
                mi_scores = mutual_info_classif(
                    X_clean, y_clean, n_neighbors=n_neighbors, random_state=42
                )
            else:
                mi_scores = mutual_info_regression(
                    X_clean, y_clean, n_neighbors=n_neighbors, random_state=42
                )

            # Count violations
            violations = sum(1 for mi in mi_scores if mi < min_mi)

            penalty = violations * 0.08 * self.penalty_scale

            logger.debug(
                f"min_mutual_information_penalty: {violations}/{len(valid_features)} "
                f"features below min_mi={min_mi}, penalty={penalty:.4f}"
            )

            return penalty

        except ImportError:
            logger.warning("min_mutual_information_penalty requires sklearn")
            return 0.0
        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"min_mutual_information_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def max_feature_entropy_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features with high entropy (high randomness/noise).

        Features with very high entropy may be noisy and add little predictive
        signal. This constraint helps filter out random or near-uniform features.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - max: float - Maximum allowed normalized entropy (default: 0.95)
            - bins: int - Number of bins for discretization (default: 20)
            - method: str - 'normalized' (0-1) or 'raw' (bits) (default: 'normalized')

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Notes
        -----
        Entropy is calculated after discretizing continuous features into bins.
        Normalized entropy divides by log(n_bins) to get a 0-1 scale where
        1 = maximum entropy (uniform distribution).

        Examples
        --------
        >>> constraint = {
        ...     'max': 0.9,  # Penalize features with >90% of max entropy
        ...     'bins': 20
        ... }
        """
        try:
            from scipy.stats import entropy

            max_entropy = constraint.get("max", 0.95)
            n_bins = constraint.get("bins", 20)
            method = constraint.get("method", "normalized")

            violations = 0

            for feature in selected_features:
                if feature not in self.data.columns:
                    continue

                values = self.data[feature].dropna().values

                if len(values) < n_bins:
                    # Not enough data for reliable entropy estimation
                    continue

                # Discretize continuous values
                hist, _ = np.histogram(values, bins=n_bins)

                # Convert to probability distribution
                prob = hist / hist.sum()

                # Calculate entropy (base 2 for bits)
                feature_entropy = entropy(prob, base=2)

                if method == "normalized":
                    # Normalize by maximum possible entropy
                    max_possible = np.log2(n_bins)
                    if max_possible > 0:
                        feature_entropy = feature_entropy / max_possible

                # Check threshold
                if feature_entropy > max_entropy:
                    violations += 1
                    logger.debug(
                        f"max_feature_entropy_penalty: {feature} has "
                        f"entropy={feature_entropy:.4f} > max={max_entropy}"
                    )

            penalty = violations * 0.06 * self.penalty_scale

            logger.debug(
                f"max_feature_entropy_penalty: {violations} high-entropy features, "
                f"penalty={penalty:.4f}"
            )

            return penalty

        except ImportError:
            logger.warning("max_feature_entropy_penalty requires scipy")
            return 0.0
        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"max_feature_entropy_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def conditional_independence_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features that are conditionally dependent given the outcome.

        Features that are highly correlated with each other after controlling
        for the outcome are redundant - they provide overlapping information.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - threshold: float - Max allowed partial correlation (default: 0.7)
            - method: str - 'partial_correlation' or 'residual' (default: 'residual')
            - max_pairs: int - Maximum pairs to check (default: 100)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Notes
        -----
        Partial correlation measures the relationship between two features
        after removing the effect of the outcome. High partial correlation
        indicates redundancy.

        The 'residual' method:
        1. Regresses each feature on the outcome
        2. Calculates correlation between residuals
        3. High residual correlation = conditional dependence

        Examples
        --------
        >>> constraint = {
        ...     'threshold': 0.6,  # Penalize pairs with partial corr > 0.6
        ...     'max_pairs': 50
        ... }
        """
        try:
            threshold = constraint.get("threshold", 0.7)
            method = constraint.get("method", "residual")
            max_pairs = constraint.get("max_pairs", 100)

            if len(selected_features) < 2:
                return 0.0

            # Get valid features
            valid_features = [f for f in selected_features if f in self.data.columns]
            if len(valid_features) < 2:
                return 0.0

            violations = 0
            pairs_checked = 0

            y = self.data[self.outcome_col].values

            # Calculate residuals for each feature (feature | outcome)
            residuals = {}
            for feature in valid_features:
                x = self.data[feature].values

                # Simple linear residual: x - E[x|y]
                # Using correlation-based adjustment
                mask = ~(np.isnan(x) | np.isnan(y))
                if sum(mask) < 10:
                    continue

                x_clean = x[mask]
                y_clean = y[mask]

                # Regress x on y (simple linear regression)
                y_mean = np.mean(y_clean)
                x_mean = np.mean(x_clean)

                cov_xy = np.mean((x_clean - x_mean) * (y_clean - y_mean))
                var_y = np.var(y_clean)

                if var_y > 1e-10:
                    beta = cov_xy / var_y
                    x_predicted = x_mean + beta * (y_clean - y_mean)
                    residuals[feature] = x_clean - x_predicted
                else:
                    residuals[feature] = x_clean - x_mean

            # Check pairwise conditional independence via residual correlation
            feature_list = list(residuals.keys())
            n_features = len(feature_list)

            for i in range(n_features):
                for j in range(i + 1, n_features):
                    if pairs_checked >= max_pairs:
                        break

                    pairs_checked += 1

                    r1 = residuals[feature_list[i]]
                    r2 = residuals[feature_list[j]]

                    # Align lengths (may differ due to NaN handling)
                    min_len = min(len(r1), len(r2))
                    if min_len < 10:
                        continue

                    try:
                        corr, _ = pearsonr(r1[:min_len], r2[:min_len])

                        if np.isfinite(corr) and abs(corr) > threshold:
                            violations += 1
                            logger.debug(
                                f"conditional_independence_penalty: "
                                f"{feature_list[i]}-{feature_list[j]} "
                                f"partial_corr={corr:.4f} > threshold={threshold}"
                            )
                    except Exception:
                        continue

                if pairs_checked >= max_pairs:
                    break

            penalty = violations * 0.07 * self.penalty_scale

            logger.debug(
                f"conditional_independence_penalty: {violations} dependent pairs "
                f"(checked {pairs_checked}), penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"conditional_independence_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    # =========================================================================
    # Interpretability Constraints
    # =========================================================================

    def feature_name_patterns_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features based on name pattern matching.

        This constraint allows including or excluding features based on their
        names, useful for enforcing domain conventions or avoiding certain
        feature types.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - include: List[str] - Patterns that must be matched (at least one)
            - exclude: List[str] - Patterns that must not be matched
            - require_all: bool - If True, all include patterns must match (default: False)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> constraint = {
        ...     'include': [r'^(?!temp_)', r'^(?!debug_)'],  # Not temp_ or debug_
        ...     'exclude': [r'_raw$', r'_test$']  # Not ending in _raw or _test
        ... }
        """
        try:
            include_patterns = constraint.get("include", [])
            exclude_patterns = constraint.get("exclude", [])
            require_all = constraint.get("require_all", False)

            violations = 0

            for feature in selected_features:
                # Check exclude patterns (must not match any)
                for pattern in exclude_patterns:
                    try:
                        if re.search(pattern, feature, re.IGNORECASE):
                            violations += 1
                            logger.debug(
                                f"feature_name_patterns_penalty: {feature} "
                                f"matches exclude pattern '{pattern}'"
                            )
                            break  # One exclude match is enough
                    except re.error:
                        continue

                # Check include patterns
                if include_patterns:
                    if require_all:
                        # Must match ALL include patterns
                        for pattern in include_patterns:
                            try:
                                if not re.search(pattern, feature, re.IGNORECASE):
                                    violations += 1
                                    break
                            except re.error:
                                continue
                    else:
                        # Must match AT LEAST ONE include pattern
                        matches_any = False
                        for pattern in include_patterns:
                            try:
                                if re.search(pattern, feature, re.IGNORECASE):
                                    matches_any = True
                                    break
                            except re.error:
                                continue
                        if not matches_any:
                            violations += 1

            penalty = violations * 0.1 * self.penalty_scale

            logger.debug(
                f"feature_name_patterns_penalty: {violations} violations, " f"penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"feature_name_patterns_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def coefficient_magnitude_bounds_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize if model coefficients fall outside specified bounds.

        This constraint helps ensure coefficients are within business-reasonable
        ranges or satisfy domain-specific requirements.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - bounds: Dict[str, Tuple[float, float]] - Per-feature bounds {name: (min, max)}
            - global_min: float - Minimum for all coefficients (optional)
            - global_max: float - Maximum for all coefficients (optional)
            - check_sign: Dict[str, str] - Expected signs {name: 'positive'|'negative'}

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> constraint = {
        ...     'bounds': {'price': (0, 10), 'quantity': (-5, 5)},
        ...     'global_max': 100,
        ...     'check_sign': {'price': 'positive', 'discount': 'negative'}
        ... }
        """
        try:
            bounds = constraint.get("bounds", {})
            global_min = constraint.get("global_min", None)
            global_max = constraint.get("global_max", None)
            check_sign = constraint.get("check_sign", {})

            if len(selected_features) == 0:
                return 0.0

            # Fit model to get coefficients
            formula = f"{self.outcome_col} ~ {' + '.join(selected_features)}"

            try:
                fit = self.model_spec.fit(self.data, formula)
                _, coeffs, _ = fit.extract_outputs()

                if coeffs is None or "estimate" not in coeffs.columns:
                    logger.debug("coefficient_magnitude_bounds_penalty: no coefficients")
                    return 0.0

                violations = 0

                for _, row in coeffs.iterrows():
                    term = row.get("term", "")
                    if term == "Intercept" or term not in selected_features:
                        continue

                    coef = row["estimate"]

                    if not np.isfinite(coef):
                        continue

                    # Check feature-specific bounds
                    if term in bounds:
                        lo, hi = bounds[term]
                        if coef < lo or coef > hi:
                            violations += 1
                            logger.debug(
                                f"coefficient_magnitude_bounds_penalty: {term}={coef:.4f} "
                                f"outside bounds [{lo}, {hi}]"
                            )
                            continue

                    # Check global bounds
                    if global_min is not None and coef < global_min:
                        violations += 1
                        continue
                    if global_max is not None and coef > global_max:
                        violations += 1
                        continue

                    # Check sign constraints
                    if term in check_sign:
                        expected_sign = check_sign[term]
                        if expected_sign == "positive" and coef < 0:
                            violations += 1
                        elif expected_sign == "negative" and coef > 0:
                            violations += 1

                penalty = violations * 0.12 * self.penalty_scale

                logger.debug(
                    f"coefficient_magnitude_bounds_penalty: {violations} violations, "
                    f"penalty={penalty:.4f}"
                )

                return penalty

            except Exception as e:
                logger.debug(f"coefficient_magnitude_bounds_penalty: fit failed: {e}")
                return 0.0

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"coefficient_magnitude_bounds_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    # =========================================================================
    # Robustness Constraints
    # =========================================================================

    def outlier_influence_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features that are heavily influenced by outliers.

        Features sensitive to outliers may produce unstable predictions.
        This constraint identifies such features using Cook's distance
        or coefficient changes when outliers are removed.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - method: str - 'cooks' or 'coefficient_change' (default: 'cooks')
            - threshold: float - Maximum Cook's D or coefficient change ratio
              (default: 0.5 for cooks, 0.2 for coefficient_change)
            - outlier_fraction: float - Fraction of top outliers to consider
              (default: 0.05 = top 5%)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            method = constraint.get("method", "cooks")
            outlier_fraction = constraint.get("outlier_fraction", 0.05)

            if method == "cooks":
                threshold = constraint.get("threshold", 0.5)
            else:
                threshold = constraint.get("threshold", 0.2)

            if len(selected_features) == 0:
                return 0.0

            violations = 0
            y = self.data[self.outcome_col].values

            for feature in selected_features:
                if feature not in self.data.columns:
                    continue

                x = self.data[feature].values
                mask = ~(np.isnan(x) | np.isnan(y))

                if sum(mask) < 20:
                    continue

                x_clean = x[mask]
                y_clean = y[mask]

                if method == "cooks":
                    # Simple Cook's distance approximation
                    # Cook's D ≈ (residual² / p*MSE) * (h_ii / (1-h_ii)²)
                    # Simplified: check if removing high-residual points changes fit
                    try:
                        from scipy.stats import linregress

                        # Fit with all data
                        slope, intercept, _, _, _ = linregress(x_clean, y_clean)
                        residuals = y_clean - (slope * x_clean + intercept)

                        # Find outliers (high residuals)
                        abs_residuals = np.abs(residuals)
                        n_outliers = max(1, int(len(residuals) * outlier_fraction))
                        outlier_idx = np.argsort(abs_residuals)[-n_outliers:]

                        # Check if any outlier has high influence
                        # Using leverage-like measure
                        x_mean = np.mean(x_clean)
                        x_var = np.var(x_clean)
                        if x_var > 1e-10:
                            leverage = 1 / len(x_clean) + (x_clean - x_mean) ** 2 / (
                                x_var * len(x_clean)
                            )
                            mse = np.mean(residuals**2)
                            if mse > 1e-10:
                                cooks_d = (residuals**2 / (2 * mse)) * (
                                    leverage / (1 - leverage) ** 2
                                )
                                max_cooks = np.max(cooks_d[outlier_idx])
                                if max_cooks > threshold:
                                    violations += 1
                    except Exception:
                        continue

                else:  # coefficient_change
                    try:
                        from scipy.stats import linregress

                        # Fit with all data
                        slope_full, _, _, _, _ = linregress(x_clean, y_clean)

                        # Fit without outliers
                        residuals = y_clean - np.mean(y_clean)  # Simple baseline
                        n_outliers = max(1, int(len(y_clean) * outlier_fraction))
                        non_outlier_mask = np.argsort(np.abs(residuals))[:-n_outliers]

                        if len(non_outlier_mask) >= 10:
                            slope_reduced, _, _, _, _ = linregress(
                                x_clean[non_outlier_mask], y_clean[non_outlier_mask]
                            )

                            # Check coefficient change
                            if abs(slope_full) > 1e-10:
                                change_ratio = abs(slope_reduced - slope_full) / abs(slope_full)
                                if change_ratio > threshold:
                                    violations += 1
                    except Exception:
                        continue

            penalty = violations * 0.1 * self.penalty_scale

            logger.debug(
                f"outlier_influence_penalty: {violations} features with high "
                f"outlier influence, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"outlier_influence_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def distribution_shift_sensitivity_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features sensitive to distribution shifts over time.

        Features whose distributions change significantly over time may
        not generalize well to future data.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - n_windows: int - Number of time windows to compare (default: 4)
            - max_drift: float - Maximum allowed KS statistic (default: 0.3)
            - method: str - 'ks' (Kolmogorov-Smirnov) or 'psi' (default: 'ks')

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            from scipy.stats import ks_2samp

            n_windows = constraint.get("n_windows", 4)
            max_drift = constraint.get("max_drift", 0.3)
            method = constraint.get("method", "ks")

            violations = 0
            n_samples = len(self.data)
            window_size = n_samples // n_windows

            if window_size < 20:
                logger.debug("distribution_shift_sensitivity_penalty: windows too small")
                return 0.0

            for feature in selected_features:
                if feature not in self.data.columns:
                    continue

                values = self.data[feature].values

                # Compare first and last windows
                first_window = values[:window_size]
                last_window = values[-window_size:]

                # Remove NaN
                first_window = first_window[~np.isnan(first_window)]
                last_window = last_window[~np.isnan(last_window)]

                if len(first_window) < 10 or len(last_window) < 10:
                    continue

                if method == "ks":
                    # Kolmogorov-Smirnov test
                    ks_stat, _ = ks_2samp(first_window, last_window)
                    if ks_stat > max_drift:
                        violations += 1
                        logger.debug(
                            f"distribution_shift_sensitivity_penalty: {feature} "
                            f"KS={ks_stat:.4f} > {max_drift}"
                        )
                else:  # PSI (Population Stability Index)
                    # Simplified PSI calculation
                    bins = np.histogram_bin_edges(
                        np.concatenate([first_window, last_window]), bins=10
                    )
                    hist1, _ = np.histogram(first_window, bins=bins, density=True)
                    hist2, _ = np.histogram(last_window, bins=bins, density=True)

                    # Add small constant to avoid division by zero
                    eps = 1e-10
                    hist1 = hist1 + eps
                    hist2 = hist2 + eps

                    psi = np.sum((hist1 - hist2) * np.log(hist1 / hist2))
                    if psi > max_drift:
                        violations += 1

            penalty = violations * 0.1 * self.penalty_scale

            logger.debug(
                f"distribution_shift_sensitivity_penalty: {violations} features "
                f"with distribution drift, penalty={penalty:.4f}"
            )

            return penalty

        except ImportError:
            logger.warning("distribution_shift_sensitivity_penalty requires scipy")
            return 0.0
        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"distribution_shift_sensitivity_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def variance_stability_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features with unstable variance across time windows.

        Features with varying variance (heteroscedasticity) may produce
        unreliable predictions in different time periods.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - n_windows: int - Number of time windows (default: 4)
            - max_cv: float - Maximum coefficient of variation of variances
              across windows (default: 0.5)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)
        """
        try:
            n_windows = constraint.get("n_windows", 4)
            max_cv = constraint.get("max_cv", 0.5)

            violations = 0
            n_samples = len(self.data)
            window_size = n_samples // n_windows

            if window_size < 10:
                logger.debug("variance_stability_penalty: windows too small")
                return 0.0

            for feature in selected_features:
                if feature not in self.data.columns:
                    continue

                values = self.data[feature].values
                window_variances = []

                for i in range(n_windows):
                    start = i * window_size
                    end = start + window_size if i < n_windows - 1 else n_samples
                    window = values[start:end]
                    window = window[~np.isnan(window)]

                    if len(window) >= 5:
                        window_variances.append(np.var(window))

                if len(window_variances) >= 2:
                    # Calculate coefficient of variation of variances
                    var_mean = np.mean(window_variances)
                    var_std = np.std(window_variances)

                    if var_mean > 1e-10:
                        cv = var_std / var_mean
                        if cv > max_cv:
                            violations += 1
                            logger.debug(
                                f"variance_stability_penalty: {feature} "
                                f"variance CV={cv:.4f} > {max_cv}"
                            )

            penalty = violations * 0.08 * self.penalty_scale

            logger.debug(
                f"variance_stability_penalty: {violations} features with "
                f"unstable variance, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"variance_stability_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def scale_sensitivity_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize features whose coefficients are sensitive to scaling.

        Features with scale-dependent coefficients may behave unpredictably
        when input scales change.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - test_scales: List[float] - Scale factors to test (default: [0.1, 10])
            - max_change: float - Maximum allowed relative change (default: 0.1)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Notes
        -----
        For well-behaved linear models, scaling a feature by k should scale
        its coefficient by 1/k. Deviations suggest numerical instability.
        """
        try:
            test_scales = constraint.get("test_scales", [0.1, 10.0])
            max_change = constraint.get("max_change", 0.1)

            if len(selected_features) == 0:
                return 0.0

            violations = 0

            # Fit original model
            formula = f"{self.outcome_col} ~ {' + '.join(selected_features)}"

            try:
                fit_original = self.model_spec.fit(self.data, formula)
                _, coeffs_original, _ = fit_original.extract_outputs()

                if coeffs_original is None or "estimate" not in coeffs_original.columns:
                    return 0.0

                # Create coefficient lookup
                original_coefs = {
                    row["term"]: row["estimate"]
                    for _, row in coeffs_original.iterrows()
                    if row.get("term") != "Intercept"
                }

                # Test each scale factor
                for scale in test_scales:
                    # Create scaled data
                    scaled_data = self.data.copy()
                    for feature in selected_features:
                        if feature in scaled_data.columns:
                            scaled_data[feature] = scaled_data[feature] * scale

                    # Fit scaled model
                    try:
                        fit_scaled = self.model_spec.fit(scaled_data, formula)
                        _, coeffs_scaled, _ = fit_scaled.extract_outputs()

                        if coeffs_scaled is None:
                            continue

                        for _, row in coeffs_scaled.iterrows():
                            term = row.get("term", "")
                            if term == "Intercept" or term not in original_coefs:
                                continue

                            scaled_coef = row["estimate"]
                            original_coef = original_coefs[term]

                            # Expected: scaled_coef ≈ original_coef / scale
                            expected = original_coef / scale

                            if abs(expected) > 1e-10:
                                relative_change = abs(scaled_coef - expected) / abs(expected)
                                if relative_change > max_change:
                                    violations += 1
                                    break  # One violation per scale is enough

                    except Exception:
                        continue

            except Exception as e:
                logger.debug(f"scale_sensitivity_penalty: fit failed: {e}")
                return 0.0

            penalty = violations * 0.08 * self.penalty_scale

            logger.debug(
                f"scale_sensitivity_penalty: {violations} scale sensitivity "
                f"violations, penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"scale_sensitivity_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    # =========================================================================
    # Causal/Fairness Constraints
    # =========================================================================

    def causal_ordering_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize violations of causal ordering constraints.

        In causal models, certain features should not be used together
        due to causal relationships (e.g., don't use a feature's
        descendant without the feature itself).

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - dag: Dict[str, List[str]] - Adjacency list {parent: [children]}
            - forbidden_pairs: List[Tuple[str, str]] - Pairs that can't coexist
            - require_ancestors: bool - If True, selecting a node requires ancestors
              (default: False)

        Returns
        -------
        penalty : float
            Penalty score (scale-aware)

        Examples
        --------
        >>> constraint = {
        ...     'dag': {'income': ['spending', 'savings']},
        ...     'forbidden_pairs': [('raw_score', 'normalized_score')]
        ... }
        """
        try:
            dag = constraint.get("dag", {})
            forbidden_pairs = constraint.get("forbidden_pairs", [])
            require_ancestors = constraint.get("require_ancestors", False)

            selected_set = set(selected_features)
            violations = 0

            # Check forbidden pairs
            for pair in forbidden_pairs:
                if len(pair) >= 2:
                    if pair[0] in selected_set and pair[1] in selected_set:
                        violations += 1
                        logger.debug(
                            f"causal_ordering_penalty: forbidden pair "
                            f"({pair[0]}, {pair[1]}) both selected"
                        )

            # Check ancestor requirements
            if require_ancestors:
                # Build child->parents mapping
                parents_of = {}
                for parent, children in dag.items():
                    for child in children:
                        if child not in parents_of:
                            parents_of[child] = []
                        parents_of[child].append(parent)

                # Check if each selected feature has required ancestors
                for feature in selected_features:
                    if feature in parents_of:
                        missing_ancestors = [
                            p for p in parents_of[feature] if p not in selected_set
                        ]
                        if missing_ancestors:
                            violations += 1
                            logger.debug(
                                f"causal_ordering_penalty: {feature} missing "
                                f"ancestors {missing_ancestors}"
                            )

            penalty = violations * 0.15 * self.penalty_scale

            logger.debug(
                f"causal_ordering_penalty: {violations} causal violations, "
                f"penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"causal_ordering_penalty failed: {e}")
            return 0.5 * self.penalty_scale

    def protected_attributes_penalty(
        self, selected_features: List[str], constraint: Dict[str, Any]
    ) -> float:
        """
        Penalize use of protected/sensitive attributes.

        For fair ML, certain attributes (race, gender, age, etc.) should
        not be used directly. This constraint also detects potential proxies.

        Parameters
        ----------
        selected_features : List[str]
            Selected feature names
        constraint : Dict
            Constraint specification with keys:
            - forbidden: List[str] - Completely forbidden features
            - proxy_patterns: List[str] - Regex patterns for proxy detection
            - restricted: Dict[str, float] - Features with maximum allowed
              correlation with protected attributes

        Returns
        -------
        penalty : float
            Penalty score (scale-aware). Heavy penalty for fairness violations.

        Examples
        --------
        >>> constraint = {
        ...     'forbidden': ['race', 'gender', 'age'],
        ...     'proxy_patterns': [r'zip_?code', r'postal', r'neighborhood']
        ... }
        """
        try:
            forbidden = set(constraint.get("forbidden", []))
            proxy_patterns = constraint.get("proxy_patterns", [])
            restricted = constraint.get("restricted", {})

            violations = 0

            for feature in selected_features:
                # Check forbidden (exact match, case-insensitive)
                if feature.lower() in {f.lower() for f in forbidden}:
                    violations += 2  # Heavy penalty
                    logger.debug(f"protected_attributes_penalty: {feature} is forbidden")
                    continue

                # Check proxy patterns
                for pattern in proxy_patterns:
                    try:
                        if re.search(pattern, feature, re.IGNORECASE):
                            violations += 1
                            logger.debug(
                                f"protected_attributes_penalty: {feature} matches "
                                f"proxy pattern '{pattern}'"
                            )
                            break
                    except re.error:
                        continue

            # Check restricted features (if protected attribute data available)
            # This is a more advanced check that requires the protected attribute
            # to be in the data
            for protected_attr, max_corr in restricted.items():
                if protected_attr not in self.data.columns:
                    continue

                protected_values = self.data[protected_attr].values

                for feature in selected_features:
                    if feature not in self.data.columns:
                        continue

                    feature_values = self.data[feature].values
                    mask = ~(np.isnan(protected_values) | np.isnan(feature_values))

                    if sum(mask) < 10:
                        continue

                    try:
                        corr, _ = pearsonr(protected_values[mask], feature_values[mask])
                        if abs(corr) > max_corr:
                            violations += 1
                            logger.debug(
                                f"protected_attributes_penalty: {feature} has "
                                f"corr={corr:.4f} with {protected_attr}"
                            )
                    except Exception:
                        continue

            # Heavy penalty for fairness violations
            penalty = violations * 0.25 * self.penalty_scale

            logger.debug(
                f"protected_attributes_penalty: {violations} fairness violations, "
                f"penalty={penalty:.4f}"
            )

            return penalty

        except self._PENALTY_EXCEPTIONS as e:
            logger.error(f"protected_attributes_penalty failed: {e}")
            return 0.5 * self.penalty_scale


def create_constrained_fitness_function(
    data: pd.DataFrame,
    outcome_col: str,
    feature_names: List[str],
    model_spec,
    base_fitness_fn,
    constraints: Dict[str, Dict[str, Any]],
    relaxation_factor_getter: Optional[callable] = None,
    cv_type: str = "timeseries",
    penalty_scale: Optional[float] = None,
) -> callable:
    """
    Create fitness function that combines performance + constraint penalties.

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Outcome column name
    feature_names : List[str]
        All candidate feature names
    model_spec : ModelSpec
        Model specification
    base_fitness_fn : Callable
        Base fitness function (performance-based)
    constraints : Dict
        Constraint specifications
    relaxation_factor_getter : Callable, optional
        Function that returns current relaxation factor (default: None = 1.0)
    cv_type : str, default='timeseries'
        Type of CV to use for stability constraints:
        - 'timeseries': TimeSeriesSplit (prevents temporal leakage)
        - 'kfold': Standard KFold (for non-time-series data)
    penalty_scale : float, optional
        Base fitness scale for calibrating penalties. If None, will be estimated
        from the first fitness evaluation.

    Returns
    -------
    fitness_fn : Callable
        Constrained fitness function

    Examples
    --------
    >>> from py_recipes.utils.model_fitness import create_model_fitness_evaluator
    >>> base_fitness = create_model_fitness_evaluator(data, 'y', linear_reg(), 'rmse')
    >>> constraints = {'p_value': {'max': 0.05, 'method': 'fdr_bh'}}
    >>> fitness_fn = create_constrained_fitness_function(
    ...     data, 'y', feature_names, linear_reg(), base_fitness, constraints,
    ...     cv_type='timeseries'  # Prevents data leakage in stability constraint
    ... )
    """
    # Track estimated penalty scale
    estimated_scale = [penalty_scale if penalty_scale is not None else 1.0]
    scale_estimated = [penalty_scale is not None]

    constraint_evaluator = ConstraintEvaluator(
        data, outcome_col, model_spec, cv_type=cv_type, penalty_scale=estimated_scale[0]
    )

    # M3: Track best strictly-feasible solution separately
    best_feasible = [None]  # (fitness, chromosome)

    def constrained_fitness(chromosome: np.ndarray) -> float:
        # Get base fitness (performance)
        base_fitness = base_fitness_fn(chromosome)

        if not np.isfinite(base_fitness) or base_fitness <= 0:
            return base_fitness  # Invalid or very poor fitness

        # Auto-estimate penalty scale from first valid fitness
        if not scale_estimated[0]:
            estimated_scale[0] = abs(base_fitness)
            constraint_evaluator.penalty_scale = estimated_scale[0]
            scale_estimated[0] = True

        # Get selected features
        selected_features = [feature_names[i] for i in range(len(chromosome)) if chromosome[i] == 1]

        # Get current relaxation factor
        relaxation_factor = 1.0
        if relaxation_factor_getter is not None:
            relaxation_factor = relaxation_factor_getter()

        # M3: Exponential tightening instead of linear
        # relaxation_factor is progress (0 to 1), where 0=start, 1=end
        # Exponential keeps constraints relaxed early, tightens rapidly later
        if relaxation_factor < 1.0:
            effective_relaxation = 1.0 - (1.0 - relaxation_factor) * np.exp(-3 * relaxation_factor)
        else:
            effective_relaxation = relaxation_factor

        # Evaluate constraints with relaxation
        penalty = constraint_evaluator.evaluate_constraints(
            selected_features, constraints, relaxation_factor=effective_relaxation
        )

        constrained = base_fitness - penalty

        # M3: Track best strictly-feasible solution
        if penalty == 0.0:
            if best_feasible[0] is None or constrained > best_feasible[0]:
                best_feasible[0] = constrained

        # Return fitness - penalty
        return constrained

    return constrained_fitness
