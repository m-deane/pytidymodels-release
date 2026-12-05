"""Advanced feature selection steps for py-recipes"""

from dataclasses import dataclass
from typing import List, Optional, Any, Dict
import warnings
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression, LinearRegression


def _is_classification_target(y: pd.Series) -> bool:
    """Heuristically decide whether ``y`` is a classification target.

    Object/string columns are always classification. Numeric columns with
    fewer than 10 distinct values are classification too -- UNLESS those
    values are genuinely fractional, in which case few distinct levels just
    means a short/rounded/discretized *regression* target (e.g. 8 unique
    float values across a small time series), never class labels. Routing a
    fractional target to LogisticRegression/RandomForestClassifier makes
    sklearn's classification-target validator raise
    "Unknown label type: continuous".
    """
    if y.dtype == "object":
        return True

    unique_vals = pd.unique(pd.Series(y).dropna())
    if len(unique_vals) >= 10:
        return False

    if pd.api.types.is_float_dtype(y) and not np.allclose(unique_vals, np.round(unique_vals)):
        return False

    return True


def _pls_vip(pls: Any) -> np.ndarray:
    """Variable Importance in Projection scores for a fitted PLSRegression.

    ``VIP_j = sqrt(p * sum_a SS_a * (w_ja / ||w_a||)^2 / sum_a SS_a)`` with
    ``SS_a = sum_k q_ka^2 * t_a't_a`` (summed over outcome columns ``k``), using
    sklearn's ``x_weights_`` (W, p x A), ``x_scores_`` (T, n x A) and
    ``y_loadings_`` (Q, n_targets x A).
    """
    W = np.asarray(pls.x_weights_, dtype=float)
    T = np.asarray(pls.x_scores_, dtype=float)
    Q = np.atleast_2d(np.asarray(pls.y_loadings_, dtype=float))
    p = W.shape[0]
    ss = np.sum(Q**2, axis=0) * np.sum(T**2, axis=0)  # (A,)
    w_norm = W / np.linalg.norm(W, axis=0, keepdims=True)
    total = np.sum(ss)
    if not np.isfinite(total) or total <= 0:
        # The components explain none of the outcome: no predictor is important.
        return np.zeros(p)
    return np.sqrt(p * (w_norm**2 @ ss) / total)


@dataclass
class StepVip:
    """Variable Importance in Projection (VIP) feature selection.

    Calculates VIP scores from a PLS model and selects features based on
    ``threshold`` OR (if supplied) keeps only the ``top_n`` highest-scoring
    variables, whichever path the caller chooses.

    Args:
        threshold: VIP threshold for feature selection (default 1.0). Variables
            with VIP > threshold are kept. Ignored when ``top_n`` is set.
        num_comp: Number of PLS components to use (default 2)
        outcome: Name of outcome column (required for supervised selection)
        top_n: If set, keep the ``top_n`` variables by VIP score regardless of
            ``threshold``. Mutually exclusive with threshold-based selection.

    Example:
        >>> rec = recipe().step_vip(outcome='y', threshold=1.0, num_comp=2)
        >>> rec = recipe().step_vip(outcome='y', top_n=5)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    threshold: float = 1.0
    num_comp: int = 2
    outcome: Optional[str] = None
    top_n: Optional[int] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepVip":
        """Prepare VIP feature selection."""
        from sklearn.cross_decomposition import PLSRegression

        if self.outcome is None:
            raise ValueError("outcome must be specified for VIP feature selection")

        # Separate predictors and outcome, keeping only numeric non-datetime columns
        X = data.drop(columns=[self.outcome])
        # Exclude datetime columns (PLS can't handle Timestamps)
        X = X.select_dtypes(exclude=["datetime64", "datetimetz"])
        # Exclude non-numeric columns (PLS requires float-convertible data)
        X = X.select_dtypes(include=[np.number])
        y = data[self.outcome]

        if X.shape[1] == 0:
            raise ValueError("No numeric predictor columns found for VIP computation")

        # PLSRegression hard-requires n_components <= min(n_samples, n_features)
        # (sklearn's rank_upper_bound check in _pls.py). num_comp defaults to 2,
        # which crashes prep() outright whenever only 1 numeric predictor column
        # is available (e.g. a univariate feature set, or the output of an
        # upstream selection step) -- cap to the available rank instead,
        # mirroring StepRfe's insufficient-columns convention and StepVip's own
        # top_n capping above.
        num_comp = min(self.num_comp, X.shape[1], data.shape[0])
        if num_comp < 1:
            raise ValueError(
                f"Cannot fit a PLS model for VIP: need at least 1 sample and "
                f"1 numeric predictor column (found {data.shape[0]} samples, "
                f"{X.shape[1]} predictor column(s))."
            )
        if num_comp < self.num_comp:
            warnings.warn(
                f"num_comp={self.num_comp} exceeds the available PLS rank "
                f"(min(n_samples={data.shape[0]}, n_predictors={X.shape[1]}) = {num_comp}). "
                f"Capping num_comp to {num_comp}."
            )

        # Fit PLS model
        pls = PLSRegression(n_components=num_comp)
        pls.fit(X, y)

        # Calculate VIP scores (Wold; Chong & Jun 2005; Mehmood et al. 2012):
        #   VIP_j = sqrt( p * sum_a SS_a * (w_ja / ||w_a||)^2 / sum_a SS_a )
        # where SS_a = q_a^2 * t_a't_a is the outcome variance explained by
        # component a (q_a = y-loading, t_a = x-scores). Weighting by
        # t_a't_a alone (the X variance a component carries) ranks
        # predictors by how much of X they span rather than how much of y
        # they explain, so pure-noise columns can score above 1.
        vip_scores = _pls_vip(pls)
        # Store VIP scores
        vip_dict = dict(zip(X.columns, vip_scores))

        if self.top_n is not None:
            # Rank-based selection: keep the top_n highest-scoring variables.
            n = min(int(self.top_n), X.shape[1])
            if n < 1:
                raise ValueError(f"top_n must be >= 1 (got {self.top_n}).")
            order = np.argsort(-vip_scores)[:n]
            selected_features = [X.columns[i] for i in order]
        else:
            # Threshold-based selection (legacy default).
            selected_features = [
                col for col, score in zip(X.columns, vip_scores) if score > self.threshold
            ]
            if X.shape[1] == 1 and not selected_features:
                # With one predictor VIP is exactly 1 by construction, so the
                # threshold carries no information; keep the lone predictor.
                warnings.warn(
                    f"StepVip: only one numeric predictor ({X.columns[0]!r}); its VIP "
                    f"is 1 by construction, so it is kept regardless of "
                    f"threshold={self.threshold}."
                )
                selected_features = [X.columns[0]]

        if len(selected_features) == 0:
            if self.top_n is not None:
                raise ValueError(f"top_n={self.top_n} produced zero features.")
            raise ValueError(
                f"No features have VIP > {self.threshold}. "
                f"Consider lowering threshold or changing num_comp."
            )

        return PreparedStepVip(
            threshold=self.threshold,
            num_comp=num_comp,
            outcome=self.outcome,
            selected_features=selected_features,
            vip_scores=vip_dict,
        )


@dataclass
class PreparedStepVip:
    """Prepared VIP feature selection step."""

    threshold: float
    num_comp: int
    outcome: str
    selected_features: List[str]
    vip_scores: Dict[str, float]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply VIP feature selection."""
        result = data.copy()

        # Keep outcome + selected features, AND every column never evaluated
        # for VIP (datetime, categorical, group ids, ...) -- mirrors StepVif's
        # convention (advanced_selection.py) so a downstream step/formula
        # referencing e.g. the date or group column doesn't lose it.
        cols_to_keep = set(self.selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)
        evaluated_cols = set(self.vip_scores.keys())
        unchecked_cols = set(data.columns) - evaluated_cols - {self.outcome}
        cols_to_keep.update(unchecked_cols)

        result = result[[col for col in data.columns if col in cols_to_keep]]

        return result


@dataclass
class StepBoruta:
    """Boruta all-relevant feature selection.

    Uses Boruta algorithm to identify all features that are statistically relevant
    to the outcome. Creates shadow features and compares real feature importance
    to maximum shadow importance.

    Args:
        outcome: Name of outcome column (required)
        max_iter: Maximum number of iterations (default 100)
        random_state: Random seed for reproducibility (default None)
        perc: Percentile of shadow feature importance to compare against (default 100)
        alpha: P-value threshold for feature importance test (default 0.05)
        n_estimators: Number of trees in the internal RandomForest estimator.
            Accepts int (e.g. 100) or the string "auto" (BorutaPy only).
            Default "auto" delegates to BorutaPy's adaptive count; passing an
            int fixes it, and the sklearn-fallback path uses the int directly.

    Example:
        >>> rec = recipe().step_boruta(outcome='y', max_iter=100)
        >>> rec = recipe().step_boruta(outcome='y', n_estimators=200)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    max_iter: int = 100
    random_state: Optional[int] = None
    perc: int = 100
    alpha: float = 0.05
    n_estimators: Any = "auto"  # int | "auto"

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepBoruta":
        """Prepare Boruta feature selection."""
        try:
            from boruta import BorutaPy

            use_boruta_py = True
        except ImportError:
            use_boruta_py = False

        # Separate predictors and outcome
        X = data.drop(columns=[self.outcome])
        y = data[self.outcome]

        # Exclude non-numeric columns (e.g., datetime, string) that can't be used by sklearn
        X = X.select_dtypes(include=[np.number])

        if use_boruta_py:
            # Use BorutaPy package if available
            # Determine if classification or regression
            if _is_classification_target(y):
                estimator = RandomForestClassifier(
                    n_jobs=-1, max_depth=5, random_state=self.random_state
                )
            else:
                estimator = RandomForestRegressor(
                    n_jobs=-1, max_depth=5, random_state=self.random_state
                )

            # Run Boruta
            boruta_selector = BorutaPy(
                estimator=estimator,
                n_estimators=self.n_estimators,
                max_iter=self.max_iter,
                perc=self.perc,
                alpha=self.alpha,
                random_state=self.random_state,
            )
            boruta_selector.fit(X.values, y.values)

            # Get selected features
            selected_mask = boruta_selector.support_
            selected_features = X.columns[selected_mask].tolist()

            # Get feature rankings
            feature_ranks = dict(zip(X.columns, boruta_selector.ranking_))

        else:
            # Manual implementation using Random Forest importance
            # BorutaPy's "auto" is meaningless here — fall back to 100.
            n_trees = self.n_estimators if isinstance(self.n_estimators, int) else 100
            if _is_classification_target(y):
                rf = RandomForestClassifier(
                    n_estimators=n_trees, max_depth=5, random_state=self.random_state, n_jobs=-1
                )
            else:
                rf = RandomForestRegressor(
                    n_estimators=n_trees, max_depth=5, random_state=self.random_state, n_jobs=-1
                )

            # Fit and get importances
            rf.fit(X.values, y.values)
            importances = rf.feature_importances_

            # Simple threshold: keep features with importance >= mean.
            # Must be >= (not strictly >): with a single predictor its
            # importance is trivially equal to the mean of a one-element
            # array, and tied importances across multiple features are
            # equally common (e.g. all-noise inputs) -- a strict ">" makes
            # both cases deterministically select zero features.
            threshold = np.mean(importances)
            selected_features = X.columns[importances >= threshold].tolist()

            # Create rankings
            ranks = np.argsort(np.argsort(-importances)) + 1
            feature_ranks = dict(zip(X.columns, ranks))

        if len(selected_features) == 0:
            raise ValueError(
                "No features selected by Boruta. " "Consider increasing max_iter or changing alpha."
            )

        return PreparedStepBoruta(
            outcome=self.outcome, selected_features=selected_features, feature_ranks=feature_ranks
        )


@dataclass
class PreparedStepBoruta:
    """Prepared Boruta feature selection step."""

    outcome: str
    selected_features: List[str]
    feature_ranks: Dict[str, int]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply Boruta feature selection."""
        result = data.copy()

        # Keep outcome + selected features, AND every column never evaluated
        # by Boruta (datetime, categorical, group ids, ...) -- mirrors
        # StepVif's convention so a downstream step/formula referencing e.g.
        # the date or group column doesn't lose it.
        cols_to_keep = set(self.selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)
        evaluated_cols = set(self.feature_ranks.keys())
        unchecked_cols = set(data.columns) - evaluated_cols - {self.outcome}
        cols_to_keep.update(unchecked_cols)

        result = result[[col for col in data.columns if col in cols_to_keep]]

        return result


@dataclass
class StepRfe:
    """Recursive Feature Elimination (RFE) feature selection.

    Recursively removes features and builds models to find the optimal subset.
    Uses model coefficients or feature importances to rank features.

    Args:
        outcome: Name of outcome column (required)
        n_features: Number of features to select (default None = select half)
        step: Number of features to remove at each iteration (default 1)
        estimator: Sklearn estimator to use (default None = LogisticRegression/LinearRegression)
        random_state: Seed for default LogisticRegression estimator (default None)

    Example:
        >>> rec = recipe().step_rfe(outcome='y', n_features=10)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    n_features: Optional[int] = None
    step: int = 1
    estimator: Optional[Any] = None
    random_state: Optional[int] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepRfe":
        """Prepare RFE feature selection."""
        # Separate predictors and outcome
        X = data.drop(columns=[self.outcome])
        y = data[self.outcome]

        # Exclude non-numeric columns (e.g., datetime, string) that can't be used by sklearn
        X = X.select_dtypes(include=[np.number])

        # sklearn's RFE hard-requires >= 2 input features regardless of
        # n_features_to_select. With 0 or 1 numeric predictor columns (a
        # univariate dataset, or upstream column-pruning) there is nothing
        # to eliminate between, so pass through gracefully instead of
        # crashing -- mirrors StepVif's insufficient-columns convention.
        if X.shape[1] < 2:
            warnings.warn(
                f"Insufficient numeric predictor columns for RFE "
                f"(found {X.shape[1]}, need >= 2). Skipping elimination "
                f"and keeping all available columns."
            )
            selected_features = list(X.columns)
            feature_ranks = {col: 1 for col in X.columns}
            return PreparedStepRfe(
                outcome=self.outcome,
                n_features=len(selected_features),
                selected_features=selected_features,
                feature_ranks=feature_ranks,
            )

        # Determine number of features to select
        if self.n_features is None:
            n_features_to_select = max(1, X.shape[1] // 2)
        else:
            n_features_to_select = min(self.n_features, X.shape[1])

        # Choose estimator if not provided
        if self.estimator is None:
            # Determine if classification or regression
            if _is_classification_target(y):
                estimator = LogisticRegression(max_iter=1000, random_state=self.random_state)
            else:
                estimator = LinearRegression()
        else:
            estimator = self.estimator

        # Run RFE
        rfe = RFE(estimator=estimator, n_features_to_select=n_features_to_select, step=self.step)
        rfe.fit(X.values, y.values)

        # Get selected features
        selected_mask = rfe.support_
        selected_features = X.columns[selected_mask].tolist()

        # Get feature rankings
        feature_ranks = dict(zip(X.columns, rfe.ranking_))

        return PreparedStepRfe(
            outcome=self.outcome,
            n_features=n_features_to_select,
            selected_features=selected_features,
            feature_ranks=feature_ranks,
        )


@dataclass
class PreparedStepRfe:
    """Prepared RFE feature selection step."""

    outcome: str
    n_features: int
    selected_features: List[str]
    feature_ranks: Dict[str, int]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """Apply RFE feature selection."""
        result = data.copy()

        # Keep outcome + selected features, AND every column never evaluated
        # by RFE (datetime, categorical, group ids, ...) -- mirrors StepVif's
        # convention so a downstream step/formula referencing e.g. the date
        # or group column doesn't lose it.
        cols_to_keep = set(self.selected_features)
        if self.outcome in result.columns:
            cols_to_keep.add(self.outcome)
        evaluated_cols = set(self.feature_ranks.keys())
        unchecked_cols = set(data.columns) - evaluated_cols - {self.outcome}
        cols_to_keep.update(unchecked_cols)

        result = result[[col for col in data.columns if col in cols_to_keep]]

        return result
