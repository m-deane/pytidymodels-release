"""
Ensemble Feature Selection Steps for py-recipes.

Advanced feature selection methods that combine multiple selection strategies
for robust, explainable feature selection on large datasets.

Steps included:
- StepSelectMonotonic: Select features with monotonic relationship to outcome
- StepSelectEnsemble: Combine multiple selection methods via voting/ranking
- StepSelectConsensusBoruta: Multi-run Boruta with bootstrap aggregation
- StepSelectAggregator: Meta-step that aggregates N selection strategies
- StepSelectScreening: Two-stage fast screening + refined selection
- StepSelectRegimeAware: Regime-switching feature selection
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any, Literal
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import Lasso, Ridge, ElasticNet
import warnings


@dataclass
class StepSelectMonotonic:
    """
    Select features with monotonic relationship to outcome.

    Tests whether each feature has a monotonic (consistently increasing or
    decreasing) relationship with the outcome. Features with strong monotonic
    relationships are more interpretable and often preferred for stakeholder
    communication.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    threshold : float, default=0.5
        Minimum absolute Spearman correlation to consider monotonic.
        Range [0, 1]. Higher values = stricter monotonicity requirement
    direction : {'any', 'positive', 'negative'}, default='any'
        Required direction of monotonic relationship:
        - 'any': Either positive or negative
        - 'positive': Only increasing relationships
        - 'negative': Only decreasing relationships
    top_n : int, optional
        Keep top N features by monotonicity strength (overrides threshold)
    test_significance : bool, default=True
        Also test for statistical significance of the correlation
    alpha : float, default=0.05
        Significance level for correlation test (if test_significance=True)
    columns : selector, optional
        Which columns to test. If None, uses all numeric columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : List[str]
        Features selected after prep
    _monotonicity_scores : Dict[str, float]
        Spearman correlation for each feature (signed)
    _pvalues : Dict[str, float]
        P-values for correlation test
    _directions : Dict[str, str]
        Direction of relationship ('positive', 'negative', or 'none')

    Examples
    --------
    >>> # Select features with strong positive monotonic relationship
    >>> rec = recipe().step_select_monotonic(
    ...     outcome='sales', threshold=0.6, direction='positive'
    ... )

    >>> # Select top 10 most monotonic features
    >>> rec = recipe().step_select_monotonic(
    ...     outcome='price', top_n=10
    ... )

    Notes
    -----
    Uses Spearman rank correlation to measure monotonicity, which is robust
    to outliers and non-linear relationships. A correlation of ±1 indicates
    perfect monotonicity.

    For stakeholder communication:
    - |ρ| > 0.7: Strong monotonic relationship
    - |ρ| > 0.5: Moderate monotonic relationship
    - |ρ| > 0.3: Weak monotonic relationship
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    threshold: float = 0.5
    direction: Literal["any", "positive", "negative"] = "any"
    top_n: Optional[int] = None
    test_significance: bool = True
    alpha: float = 0.05
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _monotonicity_scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _pvalues: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _directions: Dict[str, str] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if not (0 <= self.threshold <= 1):
            raise ValueError(f"threshold must be in [0, 1], got {self.threshold}")
        if self.direction not in ["any", "positive", "negative"]:
            raise ValueError(f"direction must be 'any', 'positive', or 'negative'")
        if not (0 < self.alpha <= 1):
            raise ValueError(f"alpha must be in (0, 1], got {self.alpha}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare by computing Spearman correlations and selecting monotonic features."""
        if self.skip or not training:
            return self

        from scipy.stats import spearmanr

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
            warnings.warn("No columns for monotonicity test")
            prepared = replace(self)
            prepared._selected_features = []
            prepared._is_prepared = True
            return prepared

        X = data[test_cols].copy()
        X = X.select_dtypes(include=[np.number])

        # Calculate Spearman correlation for each feature
        monotonicity_scores = {}
        pvalues = {}
        directions = {}

        for col in X.columns:
            # Handle missing values
            valid_idx = X[col].notna() & y.notna()
            x_valid = X[col][valid_idx]
            y_valid = y[valid_idx]

            if len(x_valid) < 3:
                monotonicity_scores[col] = 0.0
                pvalues[col] = 1.0
                directions[col] = "none"
                continue

            try:
                corr, pval = spearmanr(x_valid, y_valid)

                # Handle NaN correlation
                if np.isnan(corr):
                    corr = 0.0
                    pval = 1.0

                monotonicity_scores[col] = corr
                pvalues[col] = pval

                # Determine direction
                if corr > 0:
                    directions[col] = "positive"
                elif corr < 0:
                    directions[col] = "negative"
                else:
                    directions[col] = "none"

            except Exception as e:
                warnings.warn(f"Monotonicity test failed for feature '{col}': {e}")
                monotonicity_scores[col] = 0.0
                pvalues[col] = 1.0
                directions[col] = "none"

        # Select features based on criteria
        if self.top_n is not None:
            # Top N by absolute correlation
            sorted_features = sorted(
                monotonicity_scores.items(), key=lambda x: abs(x[1]), reverse=True
            )

            # Apply direction filter if specified
            if self.direction == "positive":
                sorted_features = [(f, s) for f, s in sorted_features if s > 0]
            elif self.direction == "negative":
                sorted_features = [(f, s) for f, s in sorted_features if s < 0]

            selected_features = [f for f, _ in sorted_features[: self.top_n]]
        else:
            # Threshold-based selection
            selected_features = []
            for col, corr in monotonicity_scores.items():
                # Check threshold
                if abs(corr) < self.threshold:
                    continue

                # Check direction
                if self.direction == "positive" and corr <= 0:
                    continue
                if self.direction == "negative" and corr >= 0:
                    continue

                # Check significance if requested
                if self.test_significance and pvalues[col] >= self.alpha:
                    continue

                selected_features.append(col)

        if len(selected_features) == 0:
            warnings.warn(
                f"No features meet monotonicity criteria. "
                f"Consider lowering threshold or changing direction."
            )
            # Keep top feature by absolute correlation as fallback
            if monotonicity_scores:
                best = max(monotonicity_scores.items(), key=lambda x: abs(x[1]))
                selected_features = [best[0]]

        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._monotonicity_scores = monotonicity_scores
        prepared._pvalues = pvalues
        prepared._directions = directions
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply monotonicity-based feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = set(self._selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)

        # Keep non-numeric columns (dates, IDs, etc.)
        for col in data.columns:
            if col not in self._monotonicity_scores:
                cols_to_keep.add(col)

        # Preserve column order
        cols_to_keep_list = [c for c in data.columns if c in cols_to_keep]
        return result[cols_to_keep_list]

    def explain(self) -> Dict[str, Any]:
        """
        Generate stakeholder-friendly explanation of feature selection.

        Returns
        -------
        Dict containing:
        - 'selected': List of selected features
        - 'rationale': Plain-English explanation per feature
        - 'scores': Monotonicity scores with interpretation
        - 'eliminated': Features that didn't meet criteria with reasons
        """
        if not self._is_prepared:
            return {"error": "Step not yet prepared"}

        def interpret_strength(corr: float) -> str:
            abs_corr = abs(corr)
            if abs_corr >= 0.7:
                return "strong"
            elif abs_corr >= 0.5:
                return "moderate"
            elif abs_corr >= 0.3:
                return "weak"
            else:
                return "very weak"

        explanations = {
            "selected": self._selected_features,
            "rationale": {},
            "scores": {},
            "eliminated": {},
        }

        for feat in self._selected_features:
            corr = self._monotonicity_scores.get(feat, 0)
            direction = self._directions.get(feat, "none")
            strength = interpret_strength(corr)
            pval = self._pvalues.get(feat, 1.0)

            explanations["rationale"][feat] = (
                f"{strength.capitalize()} {direction} monotonic relationship "
                f"(ρ={corr:.3f}, p={pval:.4f}). "
                f"As {feat} {'increases' if direction == 'positive' else 'decreases'}, "
                f"{self.outcome} tends to {'increase' if direction == 'positive' else 'decrease'}."
            )
            explanations["scores"][feat] = {
                "spearman_rho": corr,
                "p_value": pval,
                "direction": direction,
                "strength": strength,
            }

        # Explain eliminated features
        for feat, corr in self._monotonicity_scores.items():
            if feat not in self._selected_features:
                reasons = []
                if abs(corr) < self.threshold:
                    reasons.append(f"correlation {abs(corr):.3f} below threshold {self.threshold}")
                if self.direction == "positive" and corr <= 0:
                    reasons.append("not positive relationship")
                if self.direction == "negative" and corr >= 0:
                    reasons.append("not negative relationship")
                if self.test_significance and self._pvalues.get(feat, 1.0) >= self.alpha:
                    reasons.append(
                        f"not statistically significant (p={self._pvalues.get(feat, 1.0):.4f})"
                    )

                explanations["eliminated"][feat] = "; ".join(reasons) if reasons else "unknown"

        return explanations


@dataclass
class StepSelectEnsemble:
    """
    Combine multiple feature selection methods via voting or ranking.

    Runs multiple selection methods and aggregates their results using
    voting, rank aggregation, or intersection. This provides more robust
    feature selection than any single method.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    methods : List[str], default=['lasso', 'rf_importance', 'mutual_info']
        Selection methods to combine. Options:
        - 'lasso': L1 regularization
        - 'ridge': L2 regularization
        - 'elastic_net': Combined L1/L2
        - 'rf_importance': Random forest importance
        - 'mutual_info': Mutual information
        - 'correlation': Absolute correlation with outcome
        - 'anova': ANOVA F-test
        - 'variance': Feature variance
    aggregation : {'voting', 'rank_sum', 'borda', 'intersection', 'union'}
        How to combine results:
        - 'voting': Features appearing in min_votes methods
        - 'rank_sum': Sum of ranks across methods (lower = better)
        - 'borda': Borda count voting
        - 'intersection': Features selected by ALL methods
        - 'union': Features selected by ANY method
    min_votes : int, optional
        For 'voting' aggregation, minimum methods that must select feature.
        Default is ceil(len(methods)/2) (majority)
    top_n : int, optional
        Keep top N features after aggregation
    features_per_method : int or float, optional
        Features to select from each method. If float in (0,1), treated as
        proportion. If None, uses method's default selection
    random_state : int, optional
        Random seed for reproducibility
    columns : selector, optional
        Which columns to consider. If None, uses all numeric columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : List[str]
        Final selected features
    _method_selections : Dict[str, List[str]]
        Features selected by each method
    _aggregated_scores : Dict[str, float]
        Aggregated scores for ranking
    _vote_counts : Dict[str, int]
        Number of methods selecting each feature

    Examples
    --------
    >>> # Majority voting across 4 methods
    >>> rec = recipe().step_select_ensemble(
    ...     outcome='target',
    ...     methods=['lasso', 'rf_importance', 'mutual_info', 'correlation'],
    ...     aggregation='voting',
    ...     min_votes=2
    ... )

    >>> # Top 15 features by Borda count
    >>> rec = recipe().step_select_ensemble(
    ...     outcome='target',
    ...     methods=['lasso', 'rf_importance', 'anova'],
    ...     aggregation='borda',
    ...     top_n=15
    ... )

    Notes
    -----
    Ensemble selection reduces the variance in feature selection that can
    occur with single methods. Features consistently selected across multiple
    methods are more likely to be truly important.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    methods: List[str] = field(default_factory=lambda: ["lasso", "rf_importance", "mutual_info"])
    aggregation: Literal["voting", "rank_sum", "borda", "intersection", "union"] = "voting"
    min_votes: Optional[int] = None
    top_n: Optional[int] = None
    features_per_method: Union[int, float, None] = None
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _method_selections: Dict[str, List[str]] = field(default_factory=dict, init=False, repr=False)
    _method_scores: Dict[str, Dict[str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _aggregated_scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _vote_counts: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        valid_methods = [
            "lasso",
            "ridge",
            "elastic_net",
            "rf_importance",
            "mutual_info",
            "correlation",
            "anova",
            "variance",
        ]
        for method in self.methods:
            if method not in valid_methods:
                raise ValueError(f"Unknown method '{method}'. Valid: {valid_methods}")

        if len(self.methods) < 2:
            raise ValueError("Must specify at least 2 methods for ensemble")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare by running all selection methods and aggregating results."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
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
            warnings.warn("No columns for ensemble selection")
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
            warnings.warn("Insufficient data for ensemble selection")
            prepared = replace(self)
            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Determine features per method
        if self.features_per_method is None:
            n_select = max(1, len(test_cols) // 2)
        elif isinstance(self.features_per_method, float) and 0 < self.features_per_method < 1:
            n_select = max(1, int(len(test_cols) * self.features_per_method))
        else:
            n_select = int(self.features_per_method)

        # Run each selection method
        method_selections = {}
        method_scores = {}

        for method in self.methods:
            try:
                scores = self._run_method(method, X_clean, y_clean)
                method_scores[method] = scores

                # Select top features
                sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                method_selections[method] = [f for f, _ in sorted_features[:n_select]]

            except Exception as e:
                warnings.warn(f"Method '{method}' failed: {e}")
                method_selections[method] = []
                method_scores[method] = {}

        # Aggregate results
        vote_counts = {}
        for feat in test_cols:
            vote_counts[feat] = sum(
                1 for method, selected in method_selections.items() if feat in selected
            )

        # Aggregate based on strategy
        if self.aggregation == "voting":
            min_votes = self.min_votes or int(np.ceil(len(self.methods) / 2))
            selected_features = [f for f, v in vote_counts.items() if v >= min_votes]
            aggregated_scores = {f: float(v) for f, v in vote_counts.items()}

        elif self.aggregation == "intersection":
            selected_features = [f for f, v in vote_counts.items() if v == len(self.methods)]
            aggregated_scores = {f: float(v) for f, v in vote_counts.items()}

        elif self.aggregation == "union":
            selected_features = [f for f, v in vote_counts.items() if v > 0]
            aggregated_scores = {f: float(v) for f, v in vote_counts.items()}

        elif self.aggregation == "rank_sum":
            # Lower rank sum = better
            rank_sums = {f: 0.0 for f in test_cols}
            for method, scores in method_scores.items():
                if not scores:
                    continue
                # Convert scores to ranks
                sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                for rank, (feat, _) in enumerate(sorted_features, 1):
                    rank_sums[feat] += rank

            # Invert for selection (lower rank sum = higher score)
            max_rank_sum = max(rank_sums.values()) + 1
            aggregated_scores = {f: max_rank_sum - rs for f, rs in rank_sums.items()}
            sorted_features = sorted(aggregated_scores.items(), key=lambda x: x[1], reverse=True)
            # Without an explicit top_n, cut to n_select (the same per-method
            # selection size used above) instead of passing through every
            # candidate feature unfiltered.
            rank_sum_cutoff = self.top_n if self.top_n is not None else n_select
            selected_features = [f for f, _ in sorted_features[:rank_sum_cutoff]]

        elif self.aggregation == "borda":
            # Borda count: n-1 points for 1st, n-2 for 2nd, etc.
            n_features = len(test_cols)
            borda_scores = {f: 0.0 for f in test_cols}

            for method, scores in method_scores.items():
                if not scores:
                    continue
                sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)
                for rank, (feat, _) in enumerate(sorted_features):
                    borda_scores[feat] += n_features - 1 - rank

            aggregated_scores = borda_scores
            sorted_features = sorted(aggregated_scores.items(), key=lambda x: x[1], reverse=True)
            # Same rationale as rank_sum: default to n_select rather than
            # returning every candidate feature when top_n is unset.
            borda_cutoff = self.top_n if self.top_n is not None else n_select
            selected_features = [f for f, _ in sorted_features[:borda_cutoff]]

        # Apply top_n if specified
        if self.top_n is not None:
            sorted_by_score = sorted(aggregated_scores.items(), key=lambda x: x[1], reverse=True)
            selected_features = [f for f, _ in sorted_by_score[: self.top_n]]

        if len(selected_features) == 0:
            warnings.warn("No features selected by ensemble. Keeping top by vote count.")
            sorted_by_votes = sorted(vote_counts.items(), key=lambda x: x[1], reverse=True)
            selected_features = [sorted_by_votes[0][0]] if sorted_by_votes else list(X.columns[:1])

        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._method_selections = method_selections
        prepared._method_scores = method_scores
        prepared._aggregated_scores = aggregated_scores
        prepared._vote_counts = vote_counts
        prepared._is_prepared = True
        return prepared

    def _run_method(self, method: str, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Run a single selection method and return feature scores."""
        from scipy.stats import spearmanr
        from sklearn.feature_selection import mutual_info_regression, f_regression

        scores = {}
        features = list(X.columns)

        # Detect if classification or regression
        is_classification = y.dtype == "object" or len(y.unique()) < 10

        if method == "lasso":
            lasso = Lasso(alpha=0.1, random_state=self.random_state, max_iter=2000)
            lasso.fit(X, y)
            for i, feat in enumerate(features):
                scores[feat] = abs(lasso.coef_[i])

        elif method == "ridge":
            ridge = Ridge(alpha=1.0, random_state=self.random_state)
            ridge.fit(X, y)
            for i, feat in enumerate(features):
                scores[feat] = abs(ridge.coef_[i])

        elif method == "elastic_net":
            enet = ElasticNet(
                alpha=0.5, l1_ratio=0.5, random_state=self.random_state, max_iter=2000
            )
            enet.fit(X, y)
            for i, feat in enumerate(features):
                scores[feat] = abs(enet.coef_[i])

        elif method == "rf_importance":
            if is_classification:
                rf = RandomForestClassifier(
                    n_estimators=100, random_state=self.random_state, n_jobs=-1
                )
            else:
                rf = RandomForestRegressor(
                    n_estimators=100, random_state=self.random_state, n_jobs=-1
                )
            rf.fit(X, y)
            for i, feat in enumerate(features):
                scores[feat] = rf.feature_importances_[i]

        elif method == "mutual_info":
            if is_classification:
                from sklearn.feature_selection import mutual_info_classif

                mi = mutual_info_classif(X, y, random_state=self.random_state)
            else:
                mi = mutual_info_regression(X, y, random_state=self.random_state)
            for i, feat in enumerate(features):
                scores[feat] = mi[i]

        elif method == "correlation":
            for feat in features:
                corr, _ = spearmanr(X[feat], y)
                scores[feat] = abs(corr) if not np.isnan(corr) else 0.0

        elif method == "anova":
            if is_classification:
                from sklearn.feature_selection import f_classif

                f_scores, _ = f_classif(X, y)
            else:
                f_scores, _ = f_regression(X, y)
            for i, feat in enumerate(features):
                scores[feat] = f_scores[i] if not np.isnan(f_scores[i]) else 0.0

        elif method == "variance":
            for feat in features:
                scores[feat] = X[feat].var()

        return scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply ensemble feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = set(self._selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)

        # Keep non-numeric columns
        for col in data.columns:
            if col not in self._vote_counts:
                cols_to_keep.add(col)

        cols_to_keep_list = [c for c in data.columns if c in cols_to_keep]
        return result[cols_to_keep_list]

    def explain(self) -> Dict[str, Any]:
        """Generate stakeholder-friendly explanation of ensemble selection."""
        if not self._is_prepared:
            return {"error": "Step not yet prepared"}

        return {
            "selected": self._selected_features,
            "methods_used": self.methods,
            "aggregation": self.aggregation,
            "method_selections": self._method_selections,
            "vote_counts": {f: self._vote_counts.get(f, 0) for f in self._selected_features},
            "aggregated_scores": {
                f: self._aggregated_scores.get(f, 0) for f in self._selected_features
            },
            "consensus_features": [
                f for f, v in self._vote_counts.items() if v == len(self.methods)
            ],
            "summary": f"Selected {len(self._selected_features)} features using {self.aggregation} "
            f"aggregation across {len(self.methods)} methods",
        }


@dataclass
class StepSelectConsensusBoruta:
    """
    Multi-run Boruta with bootstrap aggregation for robust feature selection.

    Runs Boruta algorithm multiple times on bootstrap samples and aggregates
    results. Features consistently identified as important across runs are
    selected. More robust than single Boruta run.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    n_runs : int, default=10
        Number of Boruta runs on different bootstrap samples
    consensus_threshold : float, default=0.8
        Proportion of runs in which feature must be selected (0-1)
    max_iter : int, default=100
        Maximum iterations per Boruta run
    perc : int, default=100
        Percentile of shadow feature importance (typically 100)
    alpha : float, default=0.05
        Significance level for Boruta decision
    sample_fraction : float, default=0.8
        Fraction of data to use in each bootstrap sample
    random_state : int, optional
        Random seed for reproducibility
    columns : selector, optional
        Which columns to consider. If None, uses all numeric columns
    n_jobs : int, default=1
        Number of parallel jobs for Boruta (-1 for all cores)
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : List[str]
        Features selected by consensus
    _selection_frequencies : Dict[str, float]
        Proportion of runs selecting each feature
    _tentative_features : List[str]
        Features with intermediate consensus (0.5 <= freq < threshold)
    _rejected_features : List[str]
        Features consistently rejected

    Examples
    --------
    >>> # Select features confirmed in 80% of Boruta runs
    >>> rec = recipe().step_select_consensus_boruta(
    ...     outcome='target',
    ...     n_runs=20,
    ...     consensus_threshold=0.8
    ... )

    Notes
    -----
    Boruta identifies all-relevant features (not just the top predictive ones).
    Bootstrap aggregation reduces variance and provides selection stability.

    Features are classified as:
    - Confirmed: Selected in >= consensus_threshold runs
    - Tentative: Selected in 50-threshold% of runs (borderline)
    - Rejected: Selected in < 50% of runs
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    n_runs: int = 10
    consensus_threshold: float = 0.8
    max_iter: int = 100
    perc: int = 100
    alpha: float = 0.05
    sample_fraction: float = 0.8
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    n_jobs: int = 1
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _selection_frequencies: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _tentative_features: List[str] = field(default_factory=list, init=False, repr=False)
    _rejected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _run_results: List[List[str]] = field(default_factory=list, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.n_runs < 1:
            raise ValueError(f"n_runs must be >= 1, got {self.n_runs}")
        if not (0 < self.consensus_threshold <= 1):
            raise ValueError(
                f"consensus_threshold must be in (0, 1], got {self.consensus_threshold}"
            )
        if not (0 < self.sample_fraction <= 1):
            raise ValueError(f"sample_fraction must be in (0, 1], got {self.sample_fraction}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare by running Boruta multiple times and aggregating results."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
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
            warnings.warn("No columns for consensus Boruta")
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

        if X_clean.shape[0] < 10:
            warnings.warn("Insufficient data for consensus Boruta")
            prepared = replace(self)
            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # Run Boruta multiple times using local RNG
        rng = np.random.default_rng(self.random_state)
        selection_counts = {col: 0 for col in test_cols}
        run_results = []
        n_failed_runs = 0

        for run in range(self.n_runs):
            # Bootstrap sample
            n_samples = int(X_clean.shape[0] * self.sample_fraction)
            sample_idx = rng.choice(X_clean.shape[0], size=n_samples, replace=True)
            X_boot = X_clean.iloc[sample_idx]
            y_boot = y_clean.iloc[sample_idx]

            try:
                selected = self._run_boruta(X_boot, y_boot, run)
                run_results.append(selected)

                for feat in selected:
                    selection_counts[feat] += 1

            except Exception as e:
                warnings.warn(f"Boruta run {run} failed: {e}")
                run_results.append([])
                n_failed_runs += 1

        # Calculate selection frequencies over the runs that completed. A run
        # that completed and confirmed no feature is a result, not a failure.
        n_successful_runs = len(run_results) - n_failed_runs
        if n_successful_runs == 0:
            warnings.warn("All Boruta runs failed. Keeping all features.")
            prepared = replace(self)
            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        selection_frequencies = {
            col: count / n_successful_runs for col, count in selection_counts.items()
        }

        # Classify features
        selected_features = []
        tentative_features = []
        rejected_features = []

        for col, freq in selection_frequencies.items():
            if freq >= self.consensus_threshold:
                selected_features.append(col)
            elif freq >= 0.5:
                tentative_features.append(col)
            else:
                rejected_features.append(col)

        if len(selected_features) == 0:
            if tentative_features:
                warnings.warn(
                    f"No features meet consensus threshold {self.consensus_threshold}. "
                    f"Including tentative features."
                )
                selected_features = tentative_features
            else:
                selected_features = list(X.columns[:1])
                warnings.warn(
                    f"No feature was confirmed in at least half of the {n_successful_runs} "
                    f"completed Boruta runs; keeping only the first column "
                    f"({selected_features[0]!r})."
                )

        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._selection_frequencies = selection_frequencies
        prepared._tentative_features = tentative_features
        prepared._rejected_features = rejected_features
        prepared._run_results = run_results
        prepared._is_prepared = True
        return prepared

    def _run_boruta(self, X: pd.DataFrame, y: pd.Series, run_seed: int) -> List[str]:
        """Run single Boruta iteration."""
        # Check if BorutaPy is available
        try:
            from boruta import BorutaPy

            # Determine if classification or regression
            is_classification = y.dtype == "object" or len(y.unique()) < 10

            if is_classification:
                rf = RandomForestClassifier(
                    n_estimators=100,
                    random_state=self.random_state + run_seed if self.random_state else run_seed,
                    n_jobs=self.n_jobs,
                )
            else:
                rf = RandomForestRegressor(
                    n_estimators=100,
                    random_state=self.random_state + run_seed if self.random_state else run_seed,
                    n_jobs=self.n_jobs,
                )

            boruta = BorutaPy(
                rf,
                n_estimators="auto",
                max_iter=self.max_iter,
                perc=self.perc,
                alpha=self.alpha,
                random_state=self.random_state + run_seed if self.random_state else run_seed,
                verbose=0,
            )

            boruta.fit(X.values, y.values)

            # Get selected features
            selected = [X.columns[i] for i, s in enumerate(boruta.support_) if s]
            return selected

        except ImportError:
            # Fallback to RF importance with threshold
            return self._fallback_boruta(X, y, run_seed)

    def _fallback_boruta(self, X: pd.DataFrame, y: pd.Series, run_seed: int) -> List[str]:
        """Fallback Boruta implementation using shadow features."""
        features = list(X.columns)
        n_features = len(features)

        # Create shadow features (random permutations) using local RNG
        X_with_shadows = X.copy()
        rng = np.random.default_rng(self.random_state + run_seed if self.random_state else run_seed)

        for i in range(n_features):
            shadow_name = f"__shadow_{i}__"
            X_with_shadows[shadow_name] = rng.permutation(X.iloc[:, i].values)

        # Fit random forest
        is_classification = y.dtype == "object" or len(y.unique()) < 10
        if is_classification:
            rf = RandomForestClassifier(
                n_estimators=100,
                random_state=self.random_state + run_seed if self.random_state else run_seed,
                n_jobs=self.n_jobs,
            )
        else:
            rf = RandomForestRegressor(
                n_estimators=100,
                random_state=self.random_state + run_seed if self.random_state else run_seed,
                n_jobs=self.n_jobs,
            )

        rf.fit(X_with_shadows, y)
        importances = rf.feature_importances_

        # Get max shadow importance
        shadow_importances = importances[n_features:]
        max_shadow = np.percentile(shadow_importances, self.perc)

        # Select features with importance > max shadow
        selected = [feat for i, feat in enumerate(features) if importances[i] > max_shadow]

        return selected

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply consensus Boruta feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = set(self._selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)

        # Keep non-numeric columns
        for col in data.columns:
            if col not in self._selection_frequencies:
                cols_to_keep.add(col)

        cols_to_keep_list = [c for c in data.columns if c in cols_to_keep]
        return result[cols_to_keep_list]

    def explain(self) -> Dict[str, Any]:
        """Generate stakeholder-friendly explanation."""
        if not self._is_prepared:
            return {"error": "Step not yet prepared"}

        return {
            "selected": self._selected_features,
            "selection_frequencies": {
                f: self._selection_frequencies.get(f, 0) for f in self._selected_features
            },
            "tentative": self._tentative_features,
            "rejected": self._rejected_features,
            "n_runs": self.n_runs,
            "consensus_threshold": self.consensus_threshold,
            "summary": (
                f"Ran Boruta {self.n_runs} times. "
                f"{len(self._selected_features)} features confirmed (>{self.consensus_threshold*100:.0f}% consensus), "
                f"{len(self._tentative_features)} tentative (50-{self.consensus_threshold*100:.0f}%), "
                f"{len(self._rejected_features)} rejected."
            ),
        }


@dataclass
class StepSelectAggregator:
    """
    Meta-step that aggregates results from multiple prepared selection steps.

    Takes already-prepared selection steps and combines their results using
    various aggregation strategies. Useful for creating custom ensemble
    pipelines with heterogeneous selection methods.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    steps : List[Any]
        List of already-prepared selection steps (must have _selected_features)
    aggregation : {'voting', 'intersection', 'union', 'weighted'}
        How to combine results:
        - 'voting': Features appearing in min_votes steps
        - 'intersection': Features selected by ALL steps
        - 'union': Features selected by ANY step
        - 'weighted': Weighted voting based on step weights
    min_votes : int, optional
        For 'voting', minimum steps that must select feature
    weights : List[float], optional
        For 'weighted', weight for each step (default: equal weights)
    weighted_threshold : float, default=0.5
        For 'weighted', minimum weighted vote proportion
    top_n : int, optional
        Keep top N features after aggregation
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Examples
    --------
    >>> # Prepare individual steps first
    >>> step1 = StepSelectLasso(outcome='y', alpha=0.1).prep(data)
    >>> step2 = StepSelectShap(outcome='y', ...).prep(data)
    >>> step3 = StepSelectGranger(outcome='y', ...).prep(data)

    >>> # Aggregate with weighted voting
    >>> rec = recipe().step_select_aggregator(
    ...     outcome='y',
    ...     steps=[step1, step2, step3],
    ...     aggregation='weighted',
    ...     weights=[1.0, 2.0, 1.5]  # SHAP weighted higher
    ... )

    Notes
    -----
    This step expects pre-prepared selection steps. Use it to combine
    heterogeneous selection methods that can't be easily combined with
    StepSelectEnsemble.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    steps: List[Any] = field(default_factory=list)
    aggregation: Literal["voting", "intersection", "union", "weighted"] = "voting"
    min_votes: Optional[int] = None
    weights: Optional[List[float]] = None
    weighted_threshold: float = 0.5
    top_n: Optional[int] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _step_selections: List[List[str]] = field(default_factory=list, init=False, repr=False)
    _vote_counts: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.aggregation == "weighted" and self.weights is not None:
            if len(self.weights) != len(self.steps):
                raise ValueError(
                    f"weights length ({len(self.weights)}) must match steps length ({len(self.steps)})"
                )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare by aggregating results from provided steps."""
        if self.skip or not training:
            return self

        if len(self.steps) == 0:
            warnings.warn("No steps provided for aggregation")
            prepared = replace(self)
            prepared._selected_features = []
            prepared._is_prepared = True
            return prepared

        # Extract selections from each step
        step_selections = []
        for step in self.steps:
            if hasattr(step, "_selected_features"):
                step_selections.append(list(step._selected_features))
            else:
                warnings.warn(f"Step {type(step).__name__} has no _selected_features. Skipping.")
                step_selections.append([])

        # Get all unique features across steps
        all_features = set()
        for sel in step_selections:
            all_features.update(sel)

        # Calculate vote counts
        if self.aggregation == "weighted":
            weights = self.weights or [1.0] * len(self.steps)
            total_weight = sum(weights)

            vote_counts = {f: 0.0 for f in all_features}
            for sel, w in zip(step_selections, weights):
                for feat in sel:
                    vote_counts[feat] += w / total_weight
        else:
            vote_counts = {f: 0 for f in all_features}
            for sel in step_selections:
                for feat in sel:
                    vote_counts[feat] += 1

        # Select based on aggregation strategy
        if self.aggregation == "voting":
            min_votes = self.min_votes or int(np.ceil(len(self.steps) / 2))
            selected_features = [f for f, v in vote_counts.items() if v >= min_votes]

        elif self.aggregation == "intersection":
            selected_features = [f for f, v in vote_counts.items() if v == len(self.steps)]

        elif self.aggregation == "union":
            selected_features = [f for f, v in vote_counts.items() if v > 0]

        elif self.aggregation == "weighted":
            selected_features = [f for f, v in vote_counts.items() if v >= self.weighted_threshold]

        # Apply top_n if specified
        if self.top_n is not None and len(selected_features) > self.top_n:
            sorted_by_votes = sorted(
                [(f, vote_counts[f]) for f in selected_features], key=lambda x: x[1], reverse=True
            )
            selected_features = [f for f, _ in sorted_by_votes[: self.top_n]]

        if len(selected_features) == 0:
            warnings.warn("No features selected by aggregator. Using union fallback.")
            selected_features = list(all_features)[:10] if all_features else []

        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._step_selections = step_selections
        prepared._vote_counts = vote_counts
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply aggregated feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = set(self._selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)

        # Keep non-numeric columns
        numeric_cols = set(data.select_dtypes(include=[np.number]).columns)
        for col in data.columns:
            if col not in numeric_cols or col == self.outcome:
                cols_to_keep.add(col)

        cols_to_keep_list = [c for c in data.columns if c in cols_to_keep]
        return result[cols_to_keep_list]


@dataclass
class StepSelectScreening:
    """
    Two-stage feature selection: fast screening + refined selection.

    For large feature sets, first applies a fast univariate filter to screen
    down to a manageable number, then applies a more expensive multivariate
    method for final selection. Efficient for p >> n scenarios.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    screening_method : {'correlation', 'mutual_info', 'variance', 'anova'}
        Fast method for initial screening
    screening_top_n : int, default=100
        Number of features to keep after screening
    screening_top_p : float, optional
        Alternative: proportion of features to keep (0-1)
    refined_method : {'lasso', 'rf_importance', 'boruta', 'rfe'}
        More accurate method for final selection
    refined_top_n : int, optional
        Final number of features to select
    refined_threshold : float, optional
        Alternative: threshold for refined selection
    random_state : int, optional
        Random seed for reproducibility
    columns : selector, optional
        Which columns to consider. If None, uses all numeric columns
    n_jobs : int, default=1
        Number of parallel jobs
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : List[str]
        Final selected features
    _screened_features : List[str]
        Features after screening phase
    _screening_scores : Dict[str, float]
        Scores from screening phase
    _refined_scores : Dict[str, float]
        Scores from refined phase

    Examples
    --------
    >>> # Screen 1000 features to 100, then select top 20 with Lasso
    >>> rec = recipe().step_select_screening(
    ...     outcome='target',
    ...     screening_method='correlation',
    ...     screening_top_n=100,
    ...     refined_method='lasso',
    ...     refined_top_n=20
    ... )

    >>> # Screen to 10% of features, then use RF importance
    >>> rec = recipe().step_select_screening(
    ...     outcome='target',
    ...     screening_method='mutual_info',
    ...     screening_top_p=0.1,
    ...     refined_method='rf_importance',
    ...     refined_top_n=30
    ... )

    Notes
    -----
    This two-stage approach can reduce computational cost from O(p²) or O(p³)
    to O(p) + O(k²) where k << p is the screening size.

    Recommended screening methods by data type:
    - Continuous outcome: 'correlation' or 'mutual_info'
    - Categorical outcome: 'mutual_info' or 'anova'
    - Mixed: 'mutual_info' (works for both)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    screening_method: Literal["correlation", "mutual_info", "variance", "anova"] = "correlation"
    screening_top_n: int = 100
    screening_top_p: Optional[float] = None
    refined_method: Literal["lasso", "rf_importance", "boruta", "rfe"] = "lasso"
    refined_top_n: Optional[int] = None
    refined_threshold: Optional[float] = None
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    n_jobs: int = 1
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _screened_features: List[str] = field(default_factory=list, init=False, repr=False)
    _screening_scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _refined_scores: Dict[str, float] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.screening_top_p is not None and not (0 < self.screening_top_p <= 1):
            raise ValueError(f"screening_top_p must be in (0, 1], got {self.screening_top_p}")
        if self.refined_top_n is None and self.refined_threshold is None:
            raise ValueError("Must specify either refined_top_n or refined_threshold")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare by running two-stage selection."""
        if self.skip or not training:
            return self

        from scipy.stats import spearmanr
        from sklearn.feature_selection import mutual_info_regression, mutual_info_classif
        from sklearn.feature_selection import f_regression, f_classif, RFE

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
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
            warnings.warn("No columns for screening selection")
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
            warnings.warn("Insufficient data for screening selection")
            prepared = replace(self)
            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        is_classification = y_clean.dtype == "object" or len(y_clean.unique()) < 10

        # === PHASE 1: Screening ===
        screening_scores = {}

        if self.screening_method == "correlation":
            for col in X_clean.columns:
                corr, _ = spearmanr(X_clean[col], y_clean)
                screening_scores[col] = abs(corr) if not np.isnan(corr) else 0.0

        elif self.screening_method == "mutual_info":
            if is_classification:
                mi = mutual_info_classif(X_clean, y_clean, random_state=self.random_state)
            else:
                mi = mutual_info_regression(X_clean, y_clean, random_state=self.random_state)
            for i, col in enumerate(X_clean.columns):
                screening_scores[col] = mi[i]

        elif self.screening_method == "variance":
            for col in X_clean.columns:
                screening_scores[col] = X_clean[col].var()

        elif self.screening_method == "anova":
            if is_classification:
                f_scores, _ = f_classif(X_clean, y_clean)
            else:
                f_scores, _ = f_regression(X_clean, y_clean)
            for i, col in enumerate(X_clean.columns):
                screening_scores[col] = f_scores[i] if not np.isnan(f_scores[i]) else 0.0

        # Select screened features
        if self.screening_top_p is not None:
            n_screen = max(1, int(len(test_cols) * self.screening_top_p))
        else:
            n_screen = min(self.screening_top_n, len(test_cols))

        sorted_features = sorted(screening_scores.items(), key=lambda x: x[1], reverse=True)
        screened_features = [f for f, _ in sorted_features[:n_screen]]

        # === PHASE 2: Refined Selection ===
        X_screened = X_clean[screened_features]
        refined_scores = {}

        if self.refined_method == "lasso":
            lasso = Lasso(alpha=0.1, random_state=self.random_state, max_iter=2000)
            lasso.fit(X_screened, y_clean)
            for i, col in enumerate(screened_features):
                refined_scores[col] = abs(lasso.coef_[i])

        elif self.refined_method == "rf_importance":
            if is_classification:
                rf = RandomForestClassifier(
                    n_estimators=100, random_state=self.random_state, n_jobs=self.n_jobs
                )
            else:
                rf = RandomForestRegressor(
                    n_estimators=100, random_state=self.random_state, n_jobs=self.n_jobs
                )
            rf.fit(X_screened, y_clean)
            for i, col in enumerate(screened_features):
                refined_scores[col] = rf.feature_importances_[i]

        elif self.refined_method == "rfe":
            if is_classification:
                estimator = RandomForestClassifier(
                    n_estimators=50, random_state=self.random_state, n_jobs=self.n_jobs
                )
            else:
                estimator = RandomForestRegressor(
                    n_estimators=50, random_state=self.random_state, n_jobs=self.n_jobs
                )

            n_select = self.refined_top_n or len(screened_features) // 2
            rfe = RFE(estimator, n_features_to_select=n_select, step=1)
            rfe.fit(X_screened, y_clean)

            for i, col in enumerate(screened_features):
                # Higher rank = selected earlier = more important
                refined_scores[col] = len(screened_features) - rfe.ranking_[i] + 1

        elif self.refined_method == "boruta":
            # Use simplified Boruta with local RNG
            n_features = len(screened_features)
            X_with_shadows = X_screened.copy()
            rng = np.random.default_rng(self.random_state)

            for i in range(n_features):
                shadow_name = f"__shadow_{i}__"
                X_with_shadows[shadow_name] = rng.permutation(X_screened.iloc[:, i].values)

            if is_classification:
                rf = RandomForestClassifier(
                    n_estimators=100, random_state=self.random_state, n_jobs=self.n_jobs
                )
            else:
                rf = RandomForestRegressor(
                    n_estimators=100, random_state=self.random_state, n_jobs=self.n_jobs
                )

            rf.fit(X_with_shadows, y_clean)
            importances = rf.feature_importances_

            max_shadow = max(importances[n_features:])
            for i, col in enumerate(screened_features):
                # Score relative to shadow maximum
                refined_scores[col] = importances[i] - max_shadow

        # Final selection
        if self.refined_top_n is not None:
            sorted_refined = sorted(refined_scores.items(), key=lambda x: x[1], reverse=True)
            selected_features = [f for f, _ in sorted_refined[: self.refined_top_n]]
        else:
            selected_features = [
                f for f, s in refined_scores.items() if s >= self.refined_threshold
            ]

        if len(selected_features) == 0:
            warnings.warn("No features selected after refinement. Using top screened.")
            selected_features = screened_features[:10]

        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._screened_features = screened_features
        prepared._screening_scores = screening_scores
        prepared._refined_scores = refined_scores
        prepared._is_prepared = True
        return prepared

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply two-stage feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = set(self._selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)

        # Keep non-numeric columns
        for col in data.columns:
            if col not in self._screening_scores:
                cols_to_keep.add(col)

        cols_to_keep_list = [c for c in data.columns if c in cols_to_keep]
        return result[cols_to_keep_list]

    def explain(self) -> Dict[str, Any]:
        """Generate stakeholder-friendly explanation."""
        if not self._is_prepared:
            return {"error": "Step not yet prepared"}

        return {
            "selected": self._selected_features,
            "screening_method": self.screening_method,
            "refined_method": self.refined_method,
            "screened_count": len(self._screened_features),
            "final_count": len(self._selected_features),
            "screening_scores": {
                f: self._screening_scores.get(f, 0) for f in self._selected_features
            },
            "refined_scores": {f: self._refined_scores.get(f, 0) for f in self._selected_features},
            "summary": (
                f"Screened {len(self._screening_scores)} features to {len(self._screened_features)} "
                f"using {self.screening_method}, then refined to {len(self._selected_features)} "
                f"using {self.refined_method}."
            ),
        }


@dataclass
class StepSelectRegimeAware:
    """
    Regime-switching feature selection for time series.

    Detects market/data regimes and selects features that are important
    within each regime. Useful when feature relevance varies across
    different market conditions, economic cycles, or data states.

    Parameters
    ----------
    outcome : str
        Name of outcome variable
    n_regimes : int, default=2
        Number of regimes to detect
    regime_method : {'hmm', 'kmeans', 'volatility', 'trend'}
        Method for regime detection:
        - 'hmm': Hidden Markov Model (requires hmmlearn)
        - 'kmeans': K-means clustering on returns/changes
        - 'volatility': High/low volatility regimes
        - 'trend': Bull/bear market detection
    selection_method : {'rf_importance', 'lasso', 'correlation'}
        Method for within-regime feature selection
    top_n_per_regime : int, default=10
        Features to select per regime
    aggregate : bool, default=True
        If True, aggregate features across regimes. If False, return
        regime-specific selections
    min_regime_samples : int, default=30
        Minimum samples required per regime
    regime_column : str, optional
        Pre-existing regime column (skips detection)
    random_state : int, optional
        Random seed for reproducibility
    columns : selector, optional
        Which columns to consider. If None, uses all numeric columns
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : List[str]
        Aggregated selected features
    _regime_selections : Dict[int, List[str]]
        Features selected per regime
    _regime_scores : Dict[int, Dict[str, float]]
        Feature scores per regime
    _regime_labels : np.ndarray
        Regime assignment for each observation
    _regime_stats : Dict[int, Dict[str, Any]]
        Statistics per regime (size, characteristics)

    Examples
    --------
    >>> # Detect 3 volatility regimes, select top 15 features each
    >>> rec = recipe().step_select_regime_aware(
    ...     outcome='returns',
    ...     n_regimes=3,
    ...     regime_method='volatility',
    ...     selection_method='rf_importance',
    ...     top_n_per_regime=15
    ... )

    >>> # Use HMM for regime detection
    >>> rec = recipe().step_select_regime_aware(
    ...     outcome='sales',
    ...     n_regimes=2,
    ...     regime_method='hmm',
    ...     selection_method='lasso'
    ... )

    Notes
    -----
    Regime-aware selection is useful when:
    - Feature importance varies across market conditions
    - Relationships are non-stationary over time
    - Different economic phases require different predictors

    The aggregate=True option returns features important in ANY regime.
    Set aggregate=False to get regime-specific feature sets.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    n_regimes: int = 2
    regime_method: Literal["hmm", "kmeans", "volatility", "trend"] = "volatility"
    selection_method: Literal["rf_importance", "lasso", "correlation"] = "rf_importance"
    top_n_per_regime: int = 10
    aggregate: bool = True
    min_regime_samples: int = 30
    regime_column: Optional[str] = None
    random_state: Optional[int] = None
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _regime_selections: Dict[int, List[str]] = field(default_factory=dict, init=False, repr=False)
    _regime_scores: Dict[int, Dict[str, float]] = field(
        default_factory=dict, init=False, repr=False
    )
    _regime_labels: Optional[np.ndarray] = field(default=None, init=False, repr=False)
    _regime_stats: Dict[int, Dict[str, Any]] = field(default_factory=dict, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def __post_init__(self):
        if self.n_regimes < 2:
            raise ValueError(f"n_regimes must be >= 2, got {self.n_regimes}")
        if self.min_regime_samples < 10:
            raise ValueError(f"min_regime_samples must be >= 10, got {self.min_regime_samples}")

    def prep(self, data: pd.DataFrame, training: bool = True):
        """Prepare by detecting regimes and selecting features per regime."""
        if self.skip or not training:
            return self

        # Get outcome
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        y = data[self.outcome]

        # Resolve columns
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
            warnings.warn("No columns for regime-aware selection")
            prepared = replace(self)
            prepared._selected_features = []
            prepared._is_prepared = True
            return prepared

        X = data[test_cols].copy()
        X = X.select_dtypes(include=[np.number])

        # Handle missing values
        valid_idx = X.notna().all(axis=1) & y.notna()
        X_clean = X[valid_idx].reset_index(drop=True)
        y_clean = y[valid_idx].reset_index(drop=True)

        if X_clean.shape[0] < self.min_regime_samples * self.n_regimes:
            warnings.warn("Insufficient data for regime-aware selection")
            prepared = replace(self)
            prepared._selected_features = list(X.columns)
            prepared._is_prepared = True
            return prepared

        # === Detect Regimes ===
        if self.regime_column is not None and self.regime_column in data.columns:
            regime_labels = data[self.regime_column][valid_idx].values
        else:
            regime_labels = self._detect_regimes(y_clean)

        # === Select Features Per Regime ===
        regime_selections = {}
        regime_scores = {}
        regime_stats = {}

        unique_regimes = np.unique(regime_labels)

        for regime in unique_regimes:
            regime_mask = regime_labels == regime
            X_regime = X_clean[regime_mask]
            y_regime = y_clean[regime_mask]

            regime_stats[regime] = {
                "n_samples": len(y_regime),
                "y_mean": float(y_regime.mean()),
                "y_std": float(y_regime.std()),
                "proportion": len(y_regime) / len(y_clean),
            }

            if len(y_regime) < self.min_regime_samples:
                warnings.warn(f"Regime {regime} has only {len(y_regime)} samples. Skipping.")
                regime_selections[regime] = []
                regime_scores[regime] = {}
                continue

            # Run selection method within regime
            scores = self._select_within_regime(X_regime, y_regime)
            regime_scores[regime] = scores

            # Select top features
            sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            regime_selections[regime] = [f for f, _ in sorted_features[: self.top_n_per_regime]]

        # === Aggregate or Keep Separate ===
        if self.aggregate:
            # Union of features across regimes
            all_selected = set()
            for sel in regime_selections.values():
                all_selected.update(sel)
            selected_features = list(all_selected)
        else:
            # Return features important in majority of regimes
            feature_counts = {}
            for sel in regime_selections.values():
                for f in sel:
                    feature_counts[f] = feature_counts.get(f, 0) + 1

            threshold = len(unique_regimes) / 2
            selected_features = [f for f, c in feature_counts.items() if c >= threshold]

        if len(selected_features) == 0:
            warnings.warn("No features selected across regimes. Using top overall.")
            # Fallback to overall importance
            overall_scores = self._select_within_regime(X_clean, y_clean)
            sorted_overall = sorted(overall_scores.items(), key=lambda x: x[1], reverse=True)
            selected_features = [f for f, _ in sorted_overall[: self.top_n_per_regime]]

        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._regime_selections = regime_selections
        prepared._regime_scores = regime_scores
        prepared._regime_labels = regime_labels
        prepared._regime_stats = regime_stats
        prepared._is_prepared = True
        return prepared

    def _detect_regimes(self, y: pd.Series) -> np.ndarray:
        """Detect regimes based on outcome variable."""
        from sklearn.cluster import KMeans

        n = len(y)

        if self.regime_method == "volatility":
            # Rolling volatility-based regimes
            window = min(20, max(3, n // 10))
            rolling_std = y.rolling(window=window, min_periods=1).std()
            # Fill NaN values with forward/backward fill, then median
            rolling_std = rolling_std.ffill().bfill().fillna(rolling_std.median())
            features = rolling_std.values.reshape(-1, 1)

        elif self.regime_method == "trend":
            # Trend-based regimes (returns/changes)
            returns = y.pct_change().fillna(0)
            rolling_mean = returns.rolling(window=min(20, max(3, n // 10)), min_periods=1).mean()
            # Fill NaN values
            rolling_mean = rolling_mean.ffill().bfill().fillna(0)
            features = rolling_mean.values.reshape(-1, 1)

        elif self.regime_method == "kmeans":
            # K-means on level and change
            returns = y.pct_change().fillna(0)
            features = np.column_stack([y.fillna(y.median()).values, returns.values])

        elif self.regime_method == "hmm":
            try:
                from hmmlearn.hmm import GaussianHMM

                returns = y.pct_change().fillna(0).values.reshape(-1, 1)
                model = GaussianHMM(
                    n_components=self.n_regimes,
                    covariance_type="full",
                    n_iter=100,
                    random_state=self.random_state,
                )
                model.fit(returns)
                return model.predict(returns)

            except ImportError:
                warnings.warn("hmmlearn not available. Falling back to kmeans.")
                returns = y.pct_change().fillna(0)
                features = returns.values.reshape(-1, 1)

        # Handle any remaining NaN values
        if np.any(np.isnan(features)):
            features = np.nan_to_num(features, nan=np.nanmedian(features))

        # Apply K-means clustering
        kmeans = KMeans(n_clusters=self.n_regimes, random_state=self.random_state, n_init=10)
        labels = kmeans.fit_predict(features)

        return labels

    def _select_within_regime(self, X: pd.DataFrame, y: pd.Series) -> Dict[str, float]:
        """Select features within a single regime."""
        from scipy.stats import spearmanr

        scores = {}

        if self.selection_method == "correlation":
            for col in X.columns:
                corr, _ = spearmanr(X[col], y)
                scores[col] = abs(corr) if not np.isnan(corr) else 0.0

        elif self.selection_method == "lasso":
            lasso = Lasso(alpha=0.1, random_state=self.random_state, max_iter=2000)
            try:
                lasso.fit(X, y)
                for i, col in enumerate(X.columns):
                    scores[col] = abs(lasso.coef_[i])
            except Exception:
                # Fallback to correlation
                for col in X.columns:
                    corr, _ = spearmanr(X[col], y)
                    scores[col] = abs(corr) if not np.isnan(corr) else 0.0

        elif self.selection_method == "rf_importance":
            is_classification = y.dtype == "object" or len(y.unique()) < 10
            if is_classification:
                rf = RandomForestClassifier(
                    n_estimators=50, random_state=self.random_state, n_jobs=-1
                )
            else:
                rf = RandomForestRegressor(
                    n_estimators=50, random_state=self.random_state, n_jobs=-1
                )
            try:
                rf.fit(X, y)
                for i, col in enumerate(X.columns):
                    scores[col] = rf.feature_importances_[i]
            except Exception:
                # Fallback to correlation
                for col in X.columns:
                    corr, _ = spearmanr(X[col], y)
                    scores[col] = abs(corr) if not np.isnan(corr) else 0.0

        return scores

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply regime-aware feature selection."""
        if not self._is_prepared:
            raise RuntimeError("Step must be prepped before baking")

        if self.skip:
            return data.copy()

        result = data.copy()

        # Keep selected features and outcome
        cols_to_keep = set(self._selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)

        # Keep non-numeric columns
        numeric_cols = set(data.select_dtypes(include=[np.number]).columns)
        for col in data.columns:
            if col not in numeric_cols or col == self.outcome:
                cols_to_keep.add(col)

        cols_to_keep_list = [c for c in data.columns if c in cols_to_keep]
        return result[cols_to_keep_list]

    def explain(self) -> Dict[str, Any]:
        """Generate stakeholder-friendly explanation."""
        if not self._is_prepared:
            return {"error": "Step not yet prepared"}

        regime_explanations = {}
        for regime, stats in self._regime_stats.items():
            regime_explanations[f"Regime {regime}"] = {
                "samples": stats["n_samples"],
                "proportion": f"{stats['proportion']*100:.1f}%",
                "outcome_mean": f"{stats['y_mean']:.4f}",
                "outcome_std": f"{stats['y_std']:.4f}",
                "selected_features": self._regime_selections.get(regime, []),
            }

        return {
            "selected": self._selected_features,
            "n_regimes": self.n_regimes,
            "regime_method": self.regime_method,
            "selection_method": self.selection_method,
            "regime_details": regime_explanations,
            "aggregate": self.aggregate,
            "summary": (
                f"Detected {self.n_regimes} regimes using {self.regime_method}. "
                f"Selected {len(self._selected_features)} features "
                f"({'aggregated across' if self.aggregate else 'common to'} regimes)."
            ),
        }
