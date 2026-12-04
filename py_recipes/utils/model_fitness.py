"""
Model fitness evaluation utilities for genetic algorithm feature selection.

This module provides functions to evaluate feature subsets using parsnip models
and cross-validation for robust performance estimation.

Note: Metrics are imported lazily inside methods to avoid layer violations
(py_recipes is Layer 5, py_yardstick is Layer 6).
"""

import warnings
import numpy as np
import pandas as pd
from typing import List, Optional, Union, Callable, Dict, Any, Tuple
from sklearn.model_selection import KFold, TimeSeriesSplit

from .cv_utils import BlockedTimeSeriesSplit  # noqa: F401 — re-exported for back-compat


def create_cv_splitter(
    cv_type: str = "timeseries",
    n_splits: int = 5,
    random_state: Optional[int] = None,
    gap: int = 0,
    initial: Optional[int] = None,
    assess: Optional[int] = None,
    skip: int = 0,
    slice_limit: Optional[int] = None,
    cumulative: bool = True,
):
    """
    Create a cross-validation splitter for GA fitness evaluation.

    Delegates to :func:`py_recipes.utils.cv_utils.resolve_cv_splitter` so the GA
    fitness CV shares the single source of truth used by feature-selection steps:
    time-safe by default, warns on shuffled ``kfold``, and supports full
    ``time_series_cv``-style windowing (initial / assess / skip / slice_limit /
    cumulative) when those are supplied.

    Parameters
    ----------
    cv_type : str, default='timeseries'
        'timeseries' (default), 'blocked', or 'kfold' (non-temporal; warns).
    n_splits : int, default=5
        Number of CV folds (used when explicit windows are not given).
    random_state : int, optional
        Random seed for the kfold shuffle only.
    gap : int, default=0
        Gap between train and test (lag) for blocked / windowed splits.
    initial, assess, skip, slice_limit, cumulative :
        Optional time_series_cv-style windowing controls (rows). When any of
        initial/assess/slice_limit or a non-zero skip is set on a temporal
        cv_type, a windowed expanding/rolling splitter is returned.

    Returns
    -------
    cv_splitter : sklearn-compatible CV object

    Examples
    --------
    >>> cv = create_cv_splitter('timeseries', n_splits=5)
    >>> cv = create_cv_splitter('timeseries', initial=100, assess=20, cumulative=False)
    >>> cv = create_cv_splitter('blocked', n_splits=5, gap=10)
    """
    from .cv_utils import resolve_cv_splitter

    return resolve_cv_splitter(
        cv_type=cv_type,
        n_splits=n_splits,
        gap=gap,
        random_state=random_state,
        step_name="GA fitness CV",
        initial=initial,
        assess=assess,
        skip=skip,
        slice_limit=slice_limit,
        cumulative=cumulative,
    )


class ModelFitnessEvaluator:
    """
    Evaluate fitness of feature subsets using machine learning models.

    This class handles:
    - Model training and prediction
    - Cross-validation for robust estimates
    - Multiple evaluation metrics
    - Regression and classification tasks

    Parameters
    ----------
    data : pd.DataFrame
        Training data with outcome and predictors
    outcome_col : str
        Name of outcome column
    model_spec : ModelSpec
        Parsnip model specification to use for evaluation
    metric : str or Callable
        Metric to optimize ('rmse', 'mae', 'r_squared', 'accuracy', etc.)
        or a custom callable(y_true, y_pred) -> float
    maximize : bool
        Whether to maximize metric (True) or minimize (False)
    cv_folds : int, default=5
        Number of cross-validation folds. If 1, uses train-only evaluation
    cv_type : str, default='timeseries'
        Type of CV: 'timeseries' (default), 'blocked', or 'kfold'.
        IMPORTANT: 'timeseries' is default to prevent temporal data leakage.
        Only use 'kfold' for non-time-series data.
    cv_gap : int, default=0
        Gap between train and test sets for 'blocked' cv_type
    random_state : Optional[int]
        Random seed for CV splits (only used with kfold)

    Attributes
    ----------
    feature_names_ : List[str]
        Names of all candidate features
    n_features_ : int
        Number of candidate features
    """

    def __init__(
        self,
        data: pd.DataFrame,
        outcome_col: str,
        model_spec,
        metric: Union[str, Callable] = "rmse",
        maximize: bool = False,
        cv_folds: int = 5,
        cv_type: str = "timeseries",
        cv_gap: int = 0,
        cv_initial: Optional[int] = None,
        cv_assess: Optional[int] = None,
        cv_skip: int = 0,
        cv_slice_limit: Optional[int] = None,
        cv_window: str = "expanding",
        random_state: Optional[int] = None,
    ):
        self.data = data
        self.outcome_col = outcome_col
        self.model_spec = model_spec
        self.maximize = maximize
        self.cv_folds = cv_folds
        self.cv_type = cv_type
        self.cv_gap = cv_gap
        self.cv_initial = cv_initial
        self.cv_assess = cv_assess
        self.cv_skip = cv_skip
        self.cv_slice_limit = cv_slice_limit
        self.cv_window = cv_window
        self.random_state = random_state

        # Handle custom metric function
        if callable(metric):
            self.metric_fn = metric
            self.metric = "custom"
        else:
            self.metric = metric.lower()
            self.metric_fn = None

        # Extract feature names (numeric columns except outcome)
        # Exclude datetime/object columns that would cause formula parsing errors
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        self.feature_names_ = [col for col in numeric_cols if col != outcome_col]
        self.n_features_ = len(self.feature_names_)

        # Pre-extract numpy arrays for fast fitness evaluation
        numeric_data = data.select_dtypes(include=[np.number]).drop(
            columns=[outcome_col], errors="ignore"
        )
        self._X_array = numeric_data.values
        self._y_array = data[outcome_col].values
        self._feature_names_numeric = list(numeric_data.columns)

        # Validate metric
        self._validate_metric()

    def _validate_metric(self):
        """Validate that metric is supported."""
        # Skip validation for custom metrics
        if self.metric == "custom":
            return

        supported_metrics = {
            # Regression metrics
            "rmse",
            "mae",
            "mape",
            "smape",
            "r_squared",
            "rsq",
            "r2",
            "adjusted_r_squared",
            "adj_r2",
            # Classification metrics
            "accuracy",
            "precision",
            "recall",
            "f_meas",
            "f1",
            "auc_roc",
            "roc_auc",
            "log_loss",
            "brier_score",
        }

        if self.metric not in supported_metrics:
            raise ValueError(
                f"Unsupported metric '{self.metric}'. "
                f"Supported: {sorted(supported_metrics)}. "
                f"Or pass a custom callable(y_true, y_pred) -> float."
            )

    def _compute_metric(
        self,
        y_true: Union[pd.Series, np.ndarray],
        y_pred: Union[pd.Series, np.ndarray],
        n_features: int = 0,
    ) -> float:
        """
        Compute specified metric given true and predicted values.

        Parameters
        ----------
        y_true : array-like
            True values
        y_pred : array-like
            Predicted values
        n_features : int
            Number of features (used for adjusted_r_squared)

        Returns
        -------
        score : float
            Metric score
        """
        # Handle custom metric function
        if self.metric_fn is not None:
            return self.metric_fn(y_true, y_pred)

        # Lazy import to avoid layer violation (py_recipes is Layer 5, py_yardstick is Layer 6)
        from py_yardstick import rmse, mae, mape, r_squared, accuracy, precision, recall, f_meas

        # Convert to pandas Series if needed
        if isinstance(y_true, np.ndarray):
            y_true = pd.Series(y_true)
        if isinstance(y_pred, np.ndarray):
            y_pred = pd.Series(y_pred, index=y_true.index)

        # Compute metric
        if self.metric in ["rmse"]:
            result = rmse(y_true, y_pred)
        elif self.metric in ["mae"]:
            result = mae(y_true, y_pred)
        elif self.metric in ["mape"]:
            result = mape(y_true, y_pred)
        elif self.metric in ["smape"]:
            # Symmetric MAPE: 2 * |y - yhat| / (|y| + |yhat|)
            numerator = np.abs(y_true - y_pred)
            denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
            smape_val = np.mean(numerator / (denominator + 1e-10)) * 100
            return smape_val
        elif self.metric in ["r_squared", "rsq", "r2"]:
            result = r_squared(y_true, y_pred)
        elif self.metric in ["adjusted_r_squared", "adj_r2"]:
            # Adjusted R² = 1 - (1 - R²) * (n - 1) / (n - p - 1)
            r2_result = r_squared(y_true, y_pred)
            r2_val = r2_result.iloc[0]["value"]
            n = len(y_true)
            p = n_features
            if n - p - 1 > 0:
                adj_r2 = 1 - (1 - r2_val) * (n - 1) / (n - p - 1)
            else:
                adj_r2 = r2_val
            return adj_r2
        elif self.metric in ["accuracy"]:
            result = accuracy(y_true, y_pred)
        elif self.metric in ["precision"]:
            result = precision(y_true, y_pred)
        elif self.metric in ["recall"]:
            result = recall(y_true, y_pred)
        elif self.metric in ["f_meas", "f1"]:
            result = f_meas(y_true, y_pred)
        elif self.metric in ["auc_roc", "roc_auc"]:
            # ROC-AUC requires probability predictions
            from sklearn.metrics import roc_auc_score

            try:
                return roc_auc_score(y_true, y_pred)
            except ValueError:
                return 0.5  # Default for invalid cases
        elif self.metric in ["log_loss"]:
            from sklearn.metrics import log_loss as sklearn_log_loss

            try:
                return sklearn_log_loss(y_true, y_pred)
            except ValueError:
                return np.inf
        elif self.metric in ["brier_score"]:
            from sklearn.metrics import brier_score_loss

            try:
                return brier_score_loss(y_true, y_pred)
            except ValueError:
                return 1.0  # Worst case
        else:
            raise ValueError(f"Metric '{self.metric}' not implemented")

        # Extract scalar value from result DataFrame
        return result.iloc[0]["value"]

    def evaluate_features(self, feature_indices: np.ndarray) -> float:
        """
        Evaluate a feature subset using the model and metric.

        Parameters
        ----------
        feature_indices : np.ndarray
            Binary array indicating which features to include (1) or exclude (0)

        Returns
        -------
        fitness : float
            Fitness score (higher is better, regardless of metric direction)
        """
        # Convert binary array to feature names
        selected_features = [
            self.feature_names_[i] for i in range(len(feature_indices)) if feature_indices[i] == 1
        ]

        if len(selected_features) == 0:
            # No features selected - return worst possible fitness
            return -np.inf

        # Build formula
        formula = f"{self.outcome_col} ~ {' + '.join(selected_features)}"

        # Count actual features from the chromosome
        n_features = int(np.sum(feature_indices))

        try:
            if self.cv_folds <= 1:
                # No CV - train and evaluate on same data
                score = self._evaluate_no_cv(formula, n_features=n_features)
            else:
                # Cross-validation
                score = self._evaluate_with_cv(formula, n_features=n_features)

            # Convert to fitness (higher is better)
            # For minimize metrics (RMSE, MAE): negate so larger is better
            # For maximize metrics (R2): keep as-is
            # The GA uses argmax internally, so negative values for minimize work correctly
            if self.maximize:
                fitness = score
            else:
                fitness = -abs(score)

            return fitness

        except (ValueError, RuntimeError, np.linalg.LinAlgError, ArithmeticError) as e:
            import logging

            logger = logging.getLogger(__name__)
            logger.error(f"Model fitting failed for features: {e}")
            # Return worst possible fitness (GA maximizes fitness)
            return -np.inf

    def _evaluate_no_cv(self, formula: str, n_features: int = None) -> float:
        """Evaluate on training data without CV (for debugging/speed)."""
        warnings.warn(
            "Evaluating fitness on training data without cross-validation. "
            "Results will overfit. Use cv_folds >= 2 for reliable feature selection.",
            UserWarning,
            stacklevel=3,
        )
        fit = self.model_spec.fit(self.data, formula)
        predictions = fit.predict(self.data)

        y_true = self.data[self.outcome_col]
        y_pred = predictions[".pred"]

        return self._compute_metric(y_true, y_pred, n_features=n_features or 0)

    def _evaluate_with_cv(self, formula: str, n_features: int = None) -> float:
        """Evaluate using cross-validation with appropriate CV strategy.

        Parameters
        ----------
        formula : str
            Model formula
        n_features : int, optional
            Actual number of features (from chromosome.sum()). If None,
            counts features from the formula RHS.
        """
        cv = create_cv_splitter(
            cv_type=self.cv_type,
            n_splits=self.cv_folds,
            random_state=self.random_state,
            gap=self.cv_gap,
            initial=getattr(self, "cv_initial", None),
            assess=getattr(self, "cv_assess", None),
            skip=getattr(self, "cv_skip", 0),
            slice_limit=getattr(self, "cv_slice_limit", None),
            cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
        )

        # Determine actual feature count
        if n_features is None:
            # Count terms on the RHS of the formula
            rhs = formula.split("~")[-1].strip()
            n_features = len([t for t in rhs.split("+") if t.strip()])

        scores = []
        for train_idx, val_idx in cv.split(self.data):
            train_data = self.data.iloc[train_idx].copy()
            val_data = self.data.iloc[val_idx].copy()

            # Fit model on fold
            fit = self.model_spec.fit(train_data, formula)

            # Predict on validation fold
            predictions = fit.predict(val_data)

            y_true = val_data[self.outcome_col]
            y_pred = predictions[".pred"]

            score = self._compute_metric(y_true, y_pred, n_features=n_features)
            scores.append(score)

        # Return mean score across folds
        return np.mean(scores)

    def create_fitness_function(self) -> Callable[[np.ndarray], float]:
        """
        Create a fitness function for the genetic algorithm.

        Returns
        -------
        fitness_fn : Callable
            Function that takes a binary chromosome and returns fitness
        """

        def fitness_fn(chromosome: np.ndarray) -> float:
            return self.evaluate_features(chromosome)

        return fitness_fn


def create_model_fitness_evaluator(
    data: pd.DataFrame,
    outcome_col: str,
    model_spec,
    metric: Union[str, Callable] = "rmse",
    maximize: bool = False,
    cv_folds: int = 5,
    cv_type: str = "timeseries",
    cv_gap: int = 0,
    cv_initial: Optional[int] = None,
    cv_assess: Optional[int] = None,
    cv_skip: int = 0,
    cv_slice_limit: Optional[int] = None,
    cv_window: str = "expanding",
    random_state: Optional[int] = None,
) -> Callable[[np.ndarray], float]:
    """
    Convenience function to create a fitness evaluator.

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Outcome column name
    model_spec : ModelSpec
        Parsnip model specification
    metric : str or Callable
        Metric to optimize. Can be a string ('rmse', 'mae', 'r_squared', etc.)
        or a custom callable(y_true, y_pred) -> float.
    maximize : bool
        Whether to maximize metric
    cv_folds : int
        CV folds
    cv_type : str, default='timeseries'
        Type of CV: 'timeseries' (default), 'blocked', or 'kfold'.
        IMPORTANT: 'timeseries' is default to prevent temporal data leakage.
        Only use 'kfold' for non-time-series data.
    cv_gap : int, default=0
        Gap between train and test sets for 'blocked' cv_type
    random_state : Optional[int]
        Random seed (only used with kfold)

    Returns
    -------
    fitness_fn : Callable
        Fitness function for GA

    Examples
    --------
    >>> from py_parsnip import linear_reg
    >>> fitness_fn = create_model_fitness_evaluator(
    ...     data=train_data,
    ...     outcome_col='y',
    ...     model_spec=linear_reg(),
    ...     metric='rmse',
    ...     cv_folds=5,
    ...     cv_type='timeseries'  # TimeSeriesSplit (default)
    ... )
    >>> # Use with GeneticAlgorithm
    >>> ga = GeneticAlgorithm(n_features=10, fitness_function=fitness_fn)
    >>> best_features, best_fitness, history = ga.evolve()
    >>>
    >>> # With blocked CV for time series with gap
    >>> fitness_fn = create_model_fitness_evaluator(
    ...     data=train_data,
    ...     outcome_col='y',
    ...     model_spec=linear_reg(),
    ...     metric='rmse',
    ...     cv_type='blocked',
    ...     cv_gap=10  # 10-sample gap between train and test
    ... )
    >>>
    >>> # With custom metric
    >>> def custom_metric(y_true, y_pred):
    ...     return np.mean(np.abs(y_true - y_pred) / y_true)
    >>> fitness_fn = create_model_fitness_evaluator(
    ...     data=train_data,
    ...     outcome_col='y',
    ...     model_spec=linear_reg(),
    ...     metric=custom_metric,
    ...     maximize=False
    ... )
    """
    evaluator = ModelFitnessEvaluator(
        data=data,
        outcome_col=outcome_col,
        model_spec=model_spec,
        metric=metric,
        maximize=maximize,
        cv_folds=cv_folds,
        cv_type=cv_type,
        cv_gap=cv_gap,
        cv_initial=cv_initial,
        cv_assess=cv_assess,
        cv_skip=cv_skip,
        cv_slice_limit=cv_slice_limit,
        cv_window=cv_window,
        random_state=random_state,
    )
    return evaluator.create_fitness_function()


class RawFitnessEvaluator:
    """Fast fitness evaluator that bypasses formulaic by using direct numpy array operations.

    For GA feature selection where formulas are always simple additive (y ~ x1 + x2 + ...),
    this evaluator is ~6x faster than the standard ModelFitnessEvaluator because it skips
    formula parsing and model matrix construction entirely.

    Instead of mold/forge → engine.fit → engine.predict, this evaluator:
    1. Pre-extracts numpy arrays from the DataFrame once
    2. Pre-computes CV splits once (reused every evaluation)
    3. Creates a raw sklearn-compatible estimator from the ModelSpec
    4. For each chromosome: slices columns, clones estimator, fit/predict/score

    Parameters
    ----------
    X : np.ndarray
        Pre-extracted feature matrix of shape (n_samples, n_features)
    y : np.ndarray
        Pre-extracted outcome vector of shape (n_samples,)
    feature_names : list of str
        Column names corresponding to X columns
    model_spec : ModelSpec
        Parsnip model specification (used to extract sklearn estimator)
    metric : str or Callable
        Metric name ('rmse', 'mae', 'r_squared', etc.) or custom callable
    maximize : bool
        Whether to maximize the metric
    cv_folds : int
        Number of CV folds
    cv_type : str
        CV type: 'kfold', 'timeseries', or 'blocked'
    cv_gap : int
        Gap between train and test sets for 'blocked' cv_type
    random_state : int, optional
        Random seed for CV splits
    """

    # Mapping of (model_type, engine) -> sklearn estimator factory
    # Each factory takes a ModelSpec and returns a configured sklearn estimator
    _ESTIMATOR_FACTORIES = None  # Populated lazily

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: list,
        model_spec,
        metric: Union[str, Callable] = "rmse",
        maximize: bool = False,
        cv_folds: int = 5,
        cv_type: str = "timeseries",
        cv_gap: int = 0,
        random_state: Optional[int] = None,
    ):
        self.X = np.ascontiguousarray(X)
        self.y = np.ascontiguousarray(y)
        self.feature_names = list(feature_names)
        self.maximize = maximize
        self.cv_folds = cv_folds
        self.cv_type = cv_type
        self.cv_gap = cv_gap
        self.random_state = random_state

        # Handle custom metric function
        if callable(metric) and not isinstance(metric, str):
            self.metric_fn = metric
            self.metric = "custom"
        else:
            self.metric = metric.lower() if isinstance(metric, str) else str(metric)
            self.metric_fn = None

        # Extract the sklearn estimator from the model spec
        self._estimator = self._extract_estimator(model_spec)

        # Pre-compute CV splits (reused every evaluation)
        self._cv_splits = self._create_cv_splits()

    @classmethod
    def _get_estimator_factories(cls):
        """Lazily build the estimator factory registry."""
        if cls._ESTIMATOR_FACTORIES is not None:
            return cls._ESTIMATOR_FACTORIES

        cls._ESTIMATOR_FACTORIES = {}

        def _linear_reg_sklearn(spec):
            from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            penalty = args.get("penalty")
            mixture = args.get("mixture")
            intercept = args.get("intercept", True)
            if penalty is None or penalty == 0:
                return LinearRegression(fit_intercept=intercept)
            elif mixture is None or mixture == 0.0:
                return Ridge(alpha=penalty, fit_intercept=intercept)
            elif mixture == 1.0:
                return Lasso(alpha=penalty, fit_intercept=intercept)
            else:
                return ElasticNet(alpha=penalty, l1_ratio=mixture, fit_intercept=intercept)

        def _rand_forest_sklearn(spec):
            from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = RandomForestRegressor if mode == "regression" else RandomForestClassifier
            # Translate params
            param_map = {
                "trees": "n_estimators",
                "tree_depth": "max_depth",
                "min_n": "min_samples_split",
                "mtry": "max_features",
            }
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args.setdefault("n_estimators", 500)
            model_args.setdefault("random_state", 42)
            if "n_estimators" in model_args:
                model_args["n_estimators"] = max(1, int(model_args["n_estimators"]))
            if "min_samples_split" in model_args:
                val = model_args["min_samples_split"]
                if isinstance(val, float) and 0 < val < 1:
                    model_args["min_samples_split"] = 2
                else:
                    model_args["min_samples_split"] = max(2, int(val))
            return model_class(**model_args)

        def _decision_tree_sklearn(spec):
            from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = DecisionTreeRegressor if mode == "regression" else DecisionTreeClassifier
            param_map = {
                "tree_depth": "max_depth",
                "min_n": "min_samples_split",
                "cost_complexity": "ccp_alpha",
            }
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args.setdefault("random_state", 42)
            return model_class(**model_args)

        def _bag_tree_sklearn(spec):
            from sklearn.ensemble import BaggingRegressor, BaggingClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = BaggingRegressor if mode == "regression" else BaggingClassifier
            param_map = {"trees": "n_estimators"}
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args.setdefault("n_estimators", 50)
            model_args.setdefault("random_state", 42)
            if "n_estimators" in model_args:
                model_args["n_estimators"] = max(1, int(model_args["n_estimators"]))
            return model_class(**model_args)

        def _svm_rbf_sklearn(spec):
            from sklearn.svm import SVR, SVC

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = SVR if mode == "regression" else SVC
            param_map = {"cost": "C", "rbf_sigma": "gamma", "margin": "epsilon"}
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args["kernel"] = "rbf"
            return model_class(**model_args)

        def _svm_linear_sklearn(spec):
            from sklearn.svm import SVR, SVC

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = SVR if mode == "regression" else SVC
            param_map = {"cost": "C", "margin": "epsilon"}
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args["kernel"] = "linear"
            return model_class(**model_args)

        def _svm_poly_sklearn(spec):
            from sklearn.svm import SVR, SVC

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = SVR if mode == "regression" else SVC
            param_map = {
                "cost": "C",
                "degree": "degree",
                "scale_factor": "coef0",
                "margin": "epsilon",
            }
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args["kernel"] = "poly"
            return model_class(**model_args)

        def _nearest_neighbor_sklearn(spec):
            from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = KNeighborsRegressor if mode == "regression" else KNeighborsClassifier
            param_map = {"neighbors": "n_neighbors", "weight_func": "weights", "dist_power": "p"}
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            return model_class(**model_args)

        def _mlp_sklearn(spec):
            from sklearn.neural_network import MLPRegressor, MLPClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = MLPRegressor if mode == "regression" else MLPClassifier
            param_map = {
                "hidden_units": "hidden_layer_sizes",
                "penalty": "alpha",
                "epochs": "max_iter",
                "learn_rate": "learning_rate_init",
                "activation": "activation",
            }
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args.setdefault("random_state", 42)
            model_args.setdefault("max_iter", 1000)
            return model_class(**model_args)

        def _xgboost(spec):
            from xgboost import XGBRegressor, XGBClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = XGBRegressor if mode == "regression" else XGBClassifier
            param_map = {
                "trees": "n_estimators",
                "tree_depth": "max_depth",
                "learn_rate": "learning_rate",
                "mtry": "colsample_bytree",
                "min_n": "min_child_weight",
                "loss_reduction": "gamma",
                "sample_size": "subsample",
                "stop_iter": "early_stopping_rounds",
            }
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args.setdefault("random_state", 42)
            model_args.setdefault("verbosity", 0)
            if "n_estimators" in model_args:
                model_args["n_estimators"] = max(1, int(model_args["n_estimators"]))
            if "max_depth" in model_args:
                model_args["max_depth"] = max(1, int(model_args["max_depth"]))
            return model_class(**model_args)

        def _lightgbm(spec):
            from lightgbm import LGBMRegressor, LGBMClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = LGBMRegressor if mode == "regression" else LGBMClassifier
            param_map = {
                "trees": "n_estimators",
                "tree_depth": "max_depth",
                "learn_rate": "learning_rate",
                "min_n": "min_child_samples",
                "loss_reduction": "min_split_gain",
                "sample_size": "subsample",
            }
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args.setdefault("random_state", 42)
            model_args.setdefault("verbosity", -1)
            if "n_estimators" in model_args:
                model_args["n_estimators"] = max(1, int(model_args["n_estimators"]))
            return model_class(**model_args)

        def _catboost(spec):
            from catboost import CatBoostRegressor, CatBoostClassifier

            args = dict(spec.args) if hasattr(spec.args, "items") else {}
            mode = getattr(spec, "mode", "regression")
            model_class = CatBoostRegressor if mode == "regression" else CatBoostClassifier
            param_map = {
                "trees": "iterations",
                "tree_depth": "depth",
                "learn_rate": "learning_rate",
                "min_n": "min_data_in_leaf",
                "loss_reduction": "min_data_in_leaf",
            }
            model_args = {}
            for k, v in args.items():
                model_args[param_map.get(k, k)] = v
            model_args.setdefault("random_state", 42)
            model_args.setdefault("verbose", 0)
            return model_class(**model_args)

        # Register all factories
        cls._ESTIMATOR_FACTORIES[("linear_reg", "sklearn")] = _linear_reg_sklearn
        cls._ESTIMATOR_FACTORIES[("rand_forest", "sklearn")] = _rand_forest_sklearn
        cls._ESTIMATOR_FACTORIES[("decision_tree", "sklearn")] = _decision_tree_sklearn
        cls._ESTIMATOR_FACTORIES[("bag_tree", "sklearn")] = _bag_tree_sklearn
        cls._ESTIMATOR_FACTORIES[("svm_rbf", "sklearn")] = _svm_rbf_sklearn
        cls._ESTIMATOR_FACTORIES[("svm_linear", "sklearn")] = _svm_linear_sklearn
        cls._ESTIMATOR_FACTORIES[("svm_poly", "sklearn")] = _svm_poly_sklearn
        cls._ESTIMATOR_FACTORIES[("nearest_neighbor", "sklearn")] = _nearest_neighbor_sklearn
        cls._ESTIMATOR_FACTORIES[("mlp", "sklearn")] = _mlp_sklearn
        cls._ESTIMATOR_FACTORIES[("boost_tree", "xgboost")] = _xgboost
        cls._ESTIMATOR_FACTORIES[("boost_tree", "lightgbm")] = _lightgbm
        cls._ESTIMATOR_FACTORIES[("boost_tree", "catboost")] = _catboost

        return cls._ESTIMATOR_FACTORIES

    @classmethod
    def supports_model(cls, model_spec) -> bool:
        """Check if a ModelSpec can use the raw evaluator.

        Parameters
        ----------
        model_spec : ModelSpec or sklearn estimator
            The model specification to check.

        Returns
        -------
        bool
            True if the raw evaluator supports this model type and engine.
        """
        if not hasattr(model_spec, "model_type") or not hasattr(model_spec, "engine"):
            return False
        factories = cls._get_estimator_factories()
        key = (model_spec.model_type, model_spec.engine)
        return key in factories

    def _extract_estimator(self, model_spec):
        """Extract a sklearn-compatible estimator from a ModelSpec.

        Looks up the model type and engine in the factory registry to create
        a properly configured sklearn estimator without going through
        the mold/forge pipeline.

        Parameters
        ----------
        model_spec : ModelSpec
            Parsnip model specification.

        Returns
        -------
        estimator : sklearn-compatible estimator
            A configured but unfitted estimator.

        Raises
        ------
        ValueError
            If the model type/engine combination is not supported.
        """
        factories = self._get_estimator_factories()
        key = (model_spec.model_type, model_spec.engine)
        if key not in factories:
            supported = sorted(factories.keys())
            raise ValueError(
                f"RawFitnessEvaluator does not support model_type='{model_spec.model_type}', "
                f"engine='{model_spec.engine}'. Supported: {supported}"
            )
        return factories[key](model_spec)

    def _create_cv_splits(self):
        """Pre-compute CV split indices for reuse across all evaluations."""
        cv = create_cv_splitter(
            cv_type=self.cv_type,
            n_splits=self.cv_folds,
            random_state=self.random_state,
            gap=self.cv_gap,
            initial=getattr(self, "cv_initial", None),
            assess=getattr(self, "cv_assess", None),
            skip=getattr(self, "cv_skip", 0),
            slice_limit=getattr(self, "cv_slice_limit", None),
            cumulative=(getattr(self, "cv_window", "expanding") != "rolling"),
        )
        return list(cv.split(self.X))

    def _compute_metric(self, y_true, y_pred, n_features=0):
        """Compute metric score from numpy arrays.

        Uses sklearn metrics directly for speed, avoiding the py_yardstick
        DataFrame overhead.

        Parameters
        ----------
        y_true : np.ndarray
            True values
        y_pred : np.ndarray
            Predicted values
        n_features : int
            Number of features (for adjusted R-squared)

        Returns
        -------
        float
            Metric score
        """
        if self.metric_fn is not None:
            return self.metric_fn(y_true, y_pred)

        from sklearn.metrics import (
            mean_squared_error,
            mean_absolute_error,
            r2_score,
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
        )

        if self.metric == "rmse":
            return np.sqrt(mean_squared_error(y_true, y_pred))
        elif self.metric == "mae":
            return mean_absolute_error(y_true, y_pred)
        elif self.metric == "mape":
            mask = y_true != 0
            if not mask.any():
                return np.inf
            return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        elif self.metric == "smape":
            numerator = np.abs(y_true - y_pred)
            denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
            return np.mean(numerator / (denominator + 1e-10)) * 100
        elif self.metric in ("r_squared", "rsq", "r2"):
            return r2_score(y_true, y_pred)
        elif self.metric in ("adjusted_r_squared", "adj_r2"):
            r2 = r2_score(y_true, y_pred)
            n = len(y_true)
            p = n_features
            if n - p - 1 > 0:
                return 1 - (1 - r2) * (n - 1) / (n - p - 1)
            return r2
        elif self.metric == "accuracy":
            return accuracy_score(y_true, y_pred)
        elif self.metric == "precision":
            return precision_score(y_true, y_pred, zero_division=0)
        elif self.metric in ("recall",):
            return recall_score(y_true, y_pred, zero_division=0)
        elif self.metric in ("f_meas", "f1"):
            return f1_score(y_true, y_pred, zero_division=0)
        elif self.metric in ("auc_roc", "roc_auc"):
            from sklearn.metrics import roc_auc_score

            try:
                return roc_auc_score(y_true, y_pred)
            except ValueError:
                return 0.5
        elif self.metric == "log_loss":
            from sklearn.metrics import log_loss as sklearn_log_loss

            try:
                return sklearn_log_loss(y_true, y_pred)
            except ValueError:
                return np.inf
        elif self.metric == "brier_score":
            from sklearn.metrics import brier_score_loss

            try:
                return brier_score_loss(y_true, y_pred)
            except ValueError:
                return 1.0
        else:
            raise ValueError(f"Metric '{self.metric}' not implemented in RawFitnessEvaluator")

    def evaluate(self, chromosome: np.ndarray) -> float:
        """Evaluate a chromosome (binary feature mask) and return fitness score.

        This is the main entry point called by the GA. It selects columns from
        the pre-extracted numpy arrays, trains a fresh sklearn estimator on each
        CV fold, and returns the average metric score converted to fitness.

        Parameters
        ----------
        chromosome : np.ndarray
            Binary mask of shape (n_features,)

        Returns
        -------
        float
            Fitness score (higher is better for GA maximization)
        """
        from sklearn.base import clone

        feature_mask = chromosome.astype(bool)
        if not feature_mask.any():
            return -np.inf

        n_features = int(feature_mask.sum())
        X_selected = self.X[:, feature_mask]
        scores = []

        for train_idx, test_idx in self._cv_splits:
            X_train = X_selected[train_idx]
            X_test = X_selected[test_idx]
            y_train = self.y[train_idx]
            y_test = self.y[test_idx]

            try:
                estimator = clone(self._estimator)
                estimator.fit(X_train, y_train)
                y_pred = estimator.predict(X_test)
                score = self._compute_metric(y_test, y_pred, n_features=n_features)
                scores.append(score)
            except Exception:
                return -np.inf

        avg_score = np.mean(scores)

        # Convert to fitness (higher is better)
        if self.maximize:
            return avg_score
        else:
            return -abs(avg_score)

    def evaluate_features(self, feature_indices: np.ndarray) -> float:
        """Evaluate a feature subset (alias for evaluate, matches ModelFitnessEvaluator API).

        Parameters
        ----------
        feature_indices : np.ndarray
            Binary array indicating which features to include (1) or exclude (0)

        Returns
        -------
        float
            Fitness score (higher is better)
        """
        return self.evaluate(feature_indices)

    def create_fitness_function(self) -> Callable[[np.ndarray], float]:
        """Create a fitness function for the genetic algorithm.

        Returns
        -------
        Callable
            Function that takes a binary chromosome and returns fitness
        """
        return self.evaluate

    def get_selected_feature_names(self, chromosome: np.ndarray) -> list:
        """Get names of selected features for a chromosome.

        Parameters
        ----------
        chromosome : np.ndarray
            Binary feature mask

        Returns
        -------
        list of str
            Names of selected features
        """
        return [self.feature_names[i] for i, bit in enumerate(chromosome) if bit]


def create_raw_fitness_evaluator(
    data: pd.DataFrame,
    outcome_col: str,
    model_spec,
    metric: Union[str, Callable] = "rmse",
    maximize: bool = False,
    cv_folds: int = 5,
    cv_type: str = "timeseries",
    cv_gap: int = 0,
    random_state: Optional[int] = None,
) -> Callable[[np.ndarray], float]:
    """Create a fast fitness evaluator that bypasses formulaic.

    This is a drop-in replacement for create_model_fitness_evaluator() that uses
    direct numpy array operations instead of mold/forge, providing ~6x speedup
    for sklearn-compatible models with simple additive formulas.

    Parameters
    ----------
    data : pd.DataFrame
        Training data with outcome and predictors
    outcome_col : str
        Outcome column name
    model_spec : ModelSpec
        Parsnip model specification
    metric : str or Callable
        Metric to optimize
    maximize : bool
        Whether to maximize metric
    cv_folds : int
        CV folds
    cv_type : str
        CV type ('timeseries', 'blocked', 'kfold')
    cv_gap : int
        Gap for blocked CV
    random_state : int, optional
        Random seed

    Returns
    -------
    fitness_fn : Callable
        Fitness function for GA (same signature as create_model_fitness_evaluator)

    Raises
    ------
    ValueError
        If the model type/engine is not supported by the raw evaluator

    Examples
    --------
    >>> from py_parsnip import linear_reg
    >>> fitness_fn = create_raw_fitness_evaluator(
    ...     data=train_data,
    ...     outcome_col='y',
    ...     model_spec=linear_reg(),
    ...     metric='rmse',
    ...     cv_folds=5
    ... )
    >>> # 6x faster than create_model_fitness_evaluator for sklearn models
    """
    # Extract numeric columns only (matching ModelFitnessEvaluator behavior)
    numeric_data = data.select_dtypes(include=[np.number]).drop(
        columns=[outcome_col], errors="ignore"
    )
    X = numeric_data.values
    y = data[outcome_col].values
    feature_names = list(numeric_data.columns)

    evaluator = RawFitnessEvaluator(
        X=X,
        y=y,
        feature_names=feature_names,
        model_spec=model_spec,
        metric=metric,
        maximize=maximize,
        cv_folds=cv_folds,
        cv_type=cv_type,
        cv_gap=cv_gap,
        random_state=random_state,
    )
    return evaluator.create_fitness_function()


def create_importance_based_seeds(
    data: pd.DataFrame,
    outcome_col: str,
    feature_names: List[str],
    n_seeds: int = 5,
    top_n: Optional[int] = None,
    cv_type: str = "timeseries",
    cv_folds: int = 5,
) -> np.ndarray:
    """
    Create seed chromosomes based on univariate feature importance.

    Ranks features by absolute correlation with outcome and creates
    chromosomes with top K features for different values of K.

    IMPORTANT: For time series data, correlations are computed using only
    the training portion of the first CV fold to prevent data leakage.

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Name of outcome column
    feature_names : List[str]
        List of feature names to consider
    n_seeds : int, default=5
        Number of seed chromosomes to create
    top_n : int, optional
        Maximum features per chromosome (uses n_features//2 if None)
    cv_type : str, default='timeseries'
        Type of CV to use for preventing data leakage:
        - 'timeseries': Use only first portion of data (prevents future leakage)
        - 'kfold': Use all data (acceptable for non-time-series)
    cv_folds : int, default=5
        Number of CV folds (used to determine train portion for timeseries)

    Returns
    -------
    seed_chromosomes : np.ndarray
        Binary array of shape (n_seeds, n_features)

    Examples
    --------
    >>> seeds = create_importance_based_seeds(
    ...     data=train_data,
    ...     outcome_col='y',
    ...     feature_names=['x1', 'x2', 'x3'],
    ...     n_seeds=3,
    ...     top_n=2,
    ...     cv_type='timeseries'  # Prevents data leakage
    ... )
    >>> seeds.shape
    (3, 3)
    """
    from scipy.stats import pearsonr

    # For time series, use only the training portion of the first fold
    # This prevents data leakage from future observations
    if cv_type in ("timeseries", "blocked"):
        # Use first (cv_folds / (cv_folds + 1)) of data as training portion
        train_size = int(len(data) * cv_folds / (cv_folds + 1))
        train_size = max(train_size, 10)  # Minimum 10 samples
        correlation_data = data.iloc[:train_size]
    else:
        # For kfold, use all data (no temporal structure)
        correlation_data = data

    # Calculate correlations on appropriate data subset
    correlations = {}
    y = correlation_data[outcome_col].values

    for feature in feature_names:
        x = correlation_data[feature].values
        if len(np.unique(x)) > 1:  # Skip constant features
            try:
                corr, _ = pearsonr(x, y)
                correlations[feature] = abs(corr) if np.isfinite(corr) else 0.0
            except Exception:
                correlations[feature] = 0.0
        else:
            correlations[feature] = 0.0

    # Rank features by importance
    ranked_features = sorted(correlations.items(), key=lambda x: x[1], reverse=True)

    # Create seed chromosomes
    n_features = len(feature_names)
    if top_n is None:
        top_n = max(1, n_features // 2)

    seeds = []
    # Create chromosomes with top K features for K in range
    k_values = np.linspace(1, min(top_n, n_features), n_seeds, dtype=int)

    for k in k_values:
        chromosome = np.zeros(n_features, dtype=np.uint8)  # Use uint8 for memory efficiency
        # Select top k features
        top_k_features = [f for f, _ in ranked_features[:k]]
        for i, feature in enumerate(feature_names):
            if feature in top_k_features:
                chromosome[i] = 1
        seeds.append(chromosome)

    return np.array(seeds, dtype=np.uint8)


def create_low_correlation_seeds(
    data: pd.DataFrame,
    feature_names: List[str],
    n_seeds: int = 5,
    max_corr_threshold: float = 0.7,
    cv_type: str = "timeseries",
    cv_folds: int = 5,
) -> np.ndarray:
    """
    Create seed chromosomes with low-correlation feature sets.

    Selects features greedily to minimize inter-feature correlation,
    reducing multicollinearity.

    IMPORTANT: For time series data, correlations are computed using only
    the training portion of the first CV fold to prevent data leakage.

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    feature_names : List[str]
        List of feature names to consider
    n_seeds : int, default=5
        Number of seed chromosomes to create
    max_corr_threshold : float, default=0.7
        Maximum allowable correlation between selected features
    cv_type : str, default='timeseries'
        Type of CV to use for preventing data leakage:
        - 'timeseries': Use only first portion of data (prevents future leakage)
        - 'kfold': Use all data (acceptable for non-time-series)
    cv_folds : int, default=5
        Number of CV folds (used to determine train portion for timeseries)

    Returns
    -------
    seed_chromosomes : np.ndarray
        Binary array of shape (n_seeds, n_features)

    Examples
    --------
    >>> seeds = create_low_correlation_seeds(
    ...     data=train_data,
    ...     feature_names=['x1', 'x2', 'x3'],
    ...     n_seeds=2,
    ...     max_corr_threshold=0.5,
    ...     cv_type='timeseries'  # Prevents data leakage
    ... )
    """
    from scipy.stats import pearsonr

    n_features = len(feature_names)

    # For time series, use only the training portion of the first fold
    # This prevents data leakage from future observations
    if cv_type in ("timeseries", "blocked"):
        train_size = int(len(data) * cv_folds / (cv_folds + 1))
        train_size = max(train_size, 10)  # Minimum 10 samples
        correlation_data = data.iloc[:train_size]
    else:
        correlation_data = data

    # Calculate pairwise correlations on appropriate data subset
    corr_matrix = np.eye(n_features)
    for i in range(n_features):
        for j in range(i + 1, n_features):
            x1 = correlation_data[feature_names[i]].values
            x2 = correlation_data[feature_names[j]].values
            if len(np.unique(x1)) > 1 and len(np.unique(x2)) > 1:
                try:
                    corr, _ = pearsonr(x1, x2)
                    corr_val = abs(corr) if np.isfinite(corr) else 0.0
                    corr_matrix[i, j] = corr_val
                    corr_matrix[j, i] = corr_val
                except Exception:
                    pass  # Keep default value of 0

    seeds = []
    # Create multiple seeds with different starting features
    start_indices = np.linspace(0, n_features - 1, n_seeds, dtype=int)

    for start_idx in start_indices:
        chromosome = np.zeros(n_features, dtype=np.uint8)  # Use uint8 for memory efficiency
        selected = []

        # Start with a random feature
        selected.append(start_idx)
        chromosome[start_idx] = 1

        # Greedily add features with low correlation to selected ones
        while len(selected) < n_features:
            best_feature = None
            min_max_corr = float("inf")

            for candidate in range(n_features):
                if candidate in selected:
                    continue

                # Check max correlation with already selected features
                max_corr = max([corr_matrix[candidate, s] for s in selected])

                if max_corr < min_max_corr:
                    min_max_corr = max_corr
                    best_feature = candidate

            # Add if correlation is below threshold
            if best_feature is not None and min_max_corr < max_corr_threshold:
                selected.append(best_feature)
                chromosome[best_feature] = 1
            else:
                break  # No more features meet criteria

        seeds.append(chromosome)

    return np.array(seeds, dtype=np.uint8)


class FeatureScreener:
    """
    Pre-filter features before genetic algorithm search.

    Feature screening dramatically reduces the search space by quickly
    eliminating unpromising features using fast univariate statistics.
    This is particularly valuable for high-dimensional datasets where
    exhaustive GA search would be computationally prohibitive.

    Implements multiple screening methods that can be combined:
    1. **Correlation**: Absolute correlation with outcome
    2. **Variance**: Remove near-constant features
    3. **Mutual Information**: Non-linear relationship detection
    4. **Statistical Tests**: F-test (continuous) or chi-squared (categorical)

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Name of outcome column
    feature_names : List[str]
        Features to screen (defaults to all non-outcome columns)
    cv_type : str, default='timeseries'
        Type of CV for preventing data leakage:
        - 'timeseries': Use only first portion of data
        - 'kfold': Use all data (non-time-series)
    cv_folds : int, default=5
        Number of CV folds for train portion calculation

    Attributes
    ----------
    scores_ : Dict[str, float]
        Screening scores per feature
    rankings_ : List[str]
        Features ranked by importance (descending)
    selected_features_ : List[str]
        Features that passed screening
    screening_method_ : str
        Method used for screening

    Examples
    --------
    >>> screener = FeatureScreener(data, 'target')
    >>> # Keep top 50% of features by correlation
    >>> mask = screener.screen_by_correlation(keep_ratio=0.5)
    >>> print(f"Kept {sum(mask)} of {len(mask)} features")
    >>>
    >>> # Combine multiple filters
    >>> screener.screen_by_variance(min_variance=0.01)
    >>> screener.screen_by_correlation(keep_ratio=0.5)
    >>> mask = screener.get_combined_mask()

    References
    ----------
    Guyon, I., & Elisseeff, A. (2003). An introduction to variable and
        feature selection. JMLR, 3, 1157-1182.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        outcome_col: str,
        feature_names: Optional[List[str]] = None,
        cv_type: str = "timeseries",
        cv_folds: int = 5,
    ):
        self.data = data
        self.outcome_col = outcome_col
        self.cv_type = cv_type
        self.cv_folds = cv_folds

        # Determine feature names
        if feature_names is None:
            self.feature_names = [c for c in data.columns if c != outcome_col]
        else:
            self.feature_names = list(feature_names)

        self.n_features = len(self.feature_names)

        # For time series, use only training portion to prevent leakage
        if cv_type in ("timeseries", "blocked"):
            train_size = int(len(data) * cv_folds / (cv_folds + 1))
            train_size = max(train_size, 10)
            self._screening_data = data.iloc[:train_size]
        else:
            self._screening_data = data

        # State tracking
        self.scores_: Dict[str, float] = {}
        self.rankings_: List[str] = []
        self.selected_features_: List[str] = []
        self.screening_method_: str = ""
        self._masks: Dict[str, np.ndarray] = {}

    def screen_by_variance(self, min_variance: float = 0.01, relative: bool = True) -> np.ndarray:
        """
        Screen features by variance (remove near-constant features).

        Parameters
        ----------
        min_variance : float, default=0.01
            Minimum variance threshold
        relative : bool, default=True
            If True, use coefficient of variation (std/mean) for scale-invariance

        Returns
        -------
        mask : np.ndarray
            Boolean mask of features passing variance filter
        """
        mask = np.ones(self.n_features, dtype=bool)
        variances = {}

        for i, feature in enumerate(self.feature_names):
            x = self._screening_data[feature].values
            if relative and np.mean(np.abs(x)) > 1e-10:
                # Coefficient of variation
                var = np.std(x) / (np.abs(np.mean(x)) + 1e-10)
            else:
                var = np.var(x)

            variances[feature] = var
            if var < min_variance:
                mask[i] = False

        self._masks["variance"] = mask
        self.scores_.update(variances)
        self.screening_method_ = "variance"
        return mask

    def screen_by_correlation(
        self,
        keep_ratio: float = 0.5,
        min_correlation: Optional[float] = None,
        keep_top_n: Optional[int] = None,
    ) -> np.ndarray:
        """
        Screen features by correlation with outcome.

        Parameters
        ----------
        keep_ratio : float, default=0.5
            Fraction of features to keep (0.0 to 1.0)
        min_correlation : float, optional
            Minimum absolute correlation threshold
        keep_top_n : int, optional
            Keep exactly top N features (overrides keep_ratio)

        Returns
        -------
        mask : np.ndarray
            Boolean mask of features passing correlation filter
        """
        from scipy.stats import pearsonr

        correlations = {}
        y = self._screening_data[self.outcome_col].values

        for feature in self.feature_names:
            x = self._screening_data[feature].values
            if len(np.unique(x)) > 1:
                try:
                    corr, _ = pearsonr(x, y)
                    correlations[feature] = abs(corr) if np.isfinite(corr) else 0.0
                except Exception:
                    correlations[feature] = 0.0
            else:
                correlations[feature] = 0.0

        # Rank features
        ranked = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
        self.rankings_ = [f for f, _ in ranked]

        # Determine threshold
        if keep_top_n is not None:
            n_keep = min(keep_top_n, self.n_features)
        else:
            n_keep = max(1, int(self.n_features * keep_ratio))

        top_features = set(self.rankings_[:n_keep])

        # Apply min_correlation filter if specified
        if min_correlation is not None:
            top_features = {f for f in top_features if correlations[f] >= min_correlation}

        mask = np.array([f in top_features for f in self.feature_names])

        self._masks["correlation"] = mask
        self.scores_.update(correlations)
        self.selected_features_ = [
            f for f in self.feature_names if correlations.get(f, 0) >= (min_correlation or 0)
        ]
        self.screening_method_ = "correlation"
        return mask

    def screen_by_mutual_information(
        self,
        keep_ratio: float = 0.5,
        keep_top_n: Optional[int] = None,
        n_neighbors: int = 3,
        random_state: Optional[int] = None,
    ) -> np.ndarray:
        """
        Screen features by mutual information with outcome.

        MI captures non-linear relationships that correlation misses.
        Uses k-NN based estimator for continuous features.

        Parameters
        ----------
        keep_ratio : float, default=0.5
            Fraction of features to keep
        keep_top_n : int, optional
            Keep exactly top N features
        n_neighbors : int, default=3
            Number of neighbors for MI estimation
        random_state : int, optional
            Random seed for reproducibility

        Returns
        -------
        mask : np.ndarray
            Boolean mask of features passing MI filter
        """
        from sklearn.feature_selection import mutual_info_regression

        X = self._screening_data[self.feature_names].values
        y = self._screening_data[self.outcome_col].values

        # Calculate mutual information
        mi_scores = mutual_info_regression(X, y, n_neighbors=n_neighbors, random_state=random_state)

        mi_dict = dict(zip(self.feature_names, mi_scores))

        # Rank features
        ranked = sorted(mi_dict.items(), key=lambda x: x[1], reverse=True)
        self.rankings_ = [f for f, _ in ranked]

        # Determine how many to keep
        if keep_top_n is not None:
            n_keep = min(keep_top_n, self.n_features)
        else:
            n_keep = max(1, int(self.n_features * keep_ratio))

        top_features = set(self.rankings_[:n_keep])
        mask = np.array([f in top_features for f in self.feature_names])

        self._masks["mutual_info"] = mask
        self.scores_.update(mi_dict)
        self.screening_method_ = "mutual_information"
        return mask

    def screen_by_f_statistic(
        self, keep_ratio: float = 0.5, keep_top_n: Optional[int] = None, alpha: float = 0.05
    ) -> np.ndarray:
        """
        Screen features by F-statistic (ANOVA).

        Uses univariate linear regression F-test to measure
        feature-outcome relationship strength.

        Parameters
        ----------
        keep_ratio : float, default=0.5
            Fraction of features to keep
        keep_top_n : int, optional
            Keep exactly top N features
        alpha : float, default=0.05
            Significance level for p-value filtering

        Returns
        -------
        mask : np.ndarray
            Boolean mask of features passing F-test filter
        """
        from sklearn.feature_selection import f_regression

        X = self._screening_data[self.feature_names].values
        y = self._screening_data[self.outcome_col].values

        # Calculate F-statistics and p-values
        f_scores, p_values = f_regression(X, y)

        # Handle NaN values
        f_scores = np.nan_to_num(f_scores, nan=0.0, posinf=0.0, neginf=0.0)
        p_values = np.nan_to_num(p_values, nan=1.0)

        f_dict = dict(zip(self.feature_names, f_scores))
        p_dict = dict(zip(self.feature_names, p_values))

        # Rank by F-score
        ranked = sorted(f_dict.items(), key=lambda x: x[1], reverse=True)
        self.rankings_ = [f for f, _ in ranked]

        # Determine how many to keep
        if keep_top_n is not None:
            n_keep = min(keep_top_n, self.n_features)
        else:
            n_keep = max(1, int(self.n_features * keep_ratio))

        top_features = set(self.rankings_[:n_keep])

        # Also filter by p-value
        top_features = {f for f in top_features if p_dict.get(f, 1.0) <= alpha}

        # Ensure at least one feature
        if len(top_features) == 0:
            top_features = {self.rankings_[0]}

        mask = np.array([f in top_features for f in self.feature_names])

        self._masks["f_statistic"] = mask
        self.scores_.update(f_dict)
        self.screening_method_ = "f_statistic"
        return mask

    def screen_combined(
        self, variance_threshold: float = 0.01, keep_ratio: float = 0.5, method: str = "correlation"
    ) -> np.ndarray:
        """
        Apply combined screening: variance filter then importance filter.

        This is the recommended default screening approach:
        1. Remove near-constant features (variance filter)
        2. Rank and filter by importance (correlation/MI/F-test)

        Parameters
        ----------
        variance_threshold : float, default=0.01
            Minimum variance threshold
        keep_ratio : float, default=0.5
            Fraction to keep after importance ranking
        method : str, default='correlation'
            Importance method: 'correlation', 'mutual_info', or 'f_statistic'

        Returns
        -------
        mask : np.ndarray
            Boolean mask of features passing combined filter
        """
        # First: variance filter
        var_mask = self.screen_by_variance(min_variance=variance_threshold)

        # Second: importance filter
        if method == "correlation":
            imp_mask = self.screen_by_correlation(keep_ratio=keep_ratio)
        elif method == "mutual_info":
            imp_mask = self.screen_by_mutual_information(keep_ratio=keep_ratio)
        elif method == "f_statistic":
            imp_mask = self.screen_by_f_statistic(keep_ratio=keep_ratio)
        else:
            raise ValueError(
                f"Unknown method: {method}. Use 'correlation', 'mutual_info', or 'f_statistic'"
            )

        # Combine masks (AND)
        combined_mask = var_mask & imp_mask

        # Ensure at least one feature
        if not np.any(combined_mask):
            # Keep the top-ranked feature
            if self.rankings_:
                top_idx = self.feature_names.index(self.rankings_[0])
                combined_mask[top_idx] = True
            else:
                combined_mask[0] = True

        self._masks["combined"] = combined_mask
        self.screening_method_ = f"combined({method})"
        return combined_mask

    def get_combined_mask(self) -> np.ndarray:
        """
        Get combined mask from all applied filters (AND logic).

        Returns
        -------
        mask : np.ndarray
            Boolean mask combining all filters
        """
        if not self._masks:
            return np.ones(self.n_features, dtype=bool)

        combined = np.ones(self.n_features, dtype=bool)
        for mask in self._masks.values():
            combined = combined & mask

        # Ensure at least one feature
        if not np.any(combined):
            combined[0] = True

        return combined

    def get_screened_features(self, mask: Optional[np.ndarray] = None) -> List[str]:
        """
        Get list of features that passed screening.

        Parameters
        ----------
        mask : np.ndarray, optional
            Boolean mask to use (defaults to combined mask)

        Returns
        -------
        features : List[str]
            Feature names that passed screening
        """
        if mask is None:
            mask = self.get_combined_mask()
        return [f for f, keep in zip(self.feature_names, mask) if keep]

    def get_screening_summary(self) -> Dict[str, Any]:
        """
        Get summary of screening results.

        Returns
        -------
        summary : Dict[str, Any]
            Screening statistics and results
        """
        combined_mask = self.get_combined_mask()
        return {
            "n_original": self.n_features,
            "n_screened": int(np.sum(combined_mask)),
            "reduction_ratio": 1.0 - np.mean(combined_mask),
            "method": self.screening_method_,
            "top_features": self.rankings_[:10] if self.rankings_ else [],
            "filters_applied": list(self._masks.keys()),
        }


def screen_features_for_ga(
    data: pd.DataFrame,
    outcome_col: str,
    feature_names: Optional[List[str]] = None,
    keep_ratio: float = 0.5,
    method: str = "correlation",
    variance_threshold: float = 0.01,
    cv_type: str = "timeseries",
    cv_folds: int = 5,
) -> Tuple[List[str], np.ndarray, Dict[str, Any]]:
    """
    Convenience function to screen features before GA search.

    This two-stage approach dramatically reduces computation:
    1. Fast univariate screening to eliminate unpromising features
    2. GA search on reduced feature space

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Outcome column name
    feature_names : List[str], optional
        Features to consider (defaults to all non-outcome columns)
    keep_ratio : float, default=0.5
        Fraction of features to keep after screening
    method : str, default='correlation'
        Screening method: 'correlation', 'mutual_info', or 'f_statistic'
    variance_threshold : float, default=0.01
        Remove features with variance below this threshold
    cv_type : str, default='timeseries'
        CV type for preventing data leakage
    cv_folds : int, default=5
        Number of CV folds

    Returns
    -------
    screened_features : List[str]
        Feature names that passed screening
    mask : np.ndarray
        Boolean mask for original feature list
    summary : Dict[str, Any]
        Screening summary statistics

    Examples
    --------
    >>> # Screen features before GA
    >>> screened_features, mask, summary = screen_features_for_ga(
    ...     data=train_data,
    ...     outcome_col='target',
    ...     keep_ratio=0.5,
    ...     method='correlation',
    ...     cv_type='timeseries'
    ... )
    >>> print(f"Reduced {summary['n_original']} -> {summary['n_screened']} features")
    >>>
    >>> # Use screened features in GA
    >>> ga = GeneticAlgorithm(
    ...     n_features=len(screened_features),
    ...     fitness_function=fitness_fn
    ... )
    """
    screener = FeatureScreener(
        data=data,
        outcome_col=outcome_col,
        feature_names=feature_names,
        cv_type=cv_type,
        cv_folds=cv_folds,
    )

    mask = screener.screen_combined(
        variance_threshold=variance_threshold, keep_ratio=keep_ratio, method=method
    )

    screened_features = screener.get_screened_features(mask)
    summary = screener.get_screening_summary()

    return screened_features, mask, summary


class MultiFidelityEvaluator:
    """
    Multi-fidelity fitness evaluation for genetic algorithms.

    Uses cheaper (lower fidelity) evaluations early in the search and
    progressively increases fidelity as the search converges. This
    dramatically reduces computation while maintaining solution quality.

    Fidelity levels are controlled by:
    - Number of CV folds (fewer = cheaper)
    - Training data fraction (smaller = cheaper)
    - Model complexity (simpler = cheaper)

    The key insight is that low-fidelity evaluations are sufficient to
    distinguish very good from very bad solutions early on. High-fidelity
    evaluations are only needed to fine-tune the final selection.

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Outcome column name
    model_spec : ModelSpec
        Parsnip model specification
    metric : str or Callable
        Metric to optimize
    maximize : bool
        Whether to maximize metric
    fidelity_levels : List[Dict]
        Fidelity configurations, from lowest to highest. Each dict has:
        - 'cv_folds': Number of CV folds
        - 'data_fraction': Fraction of training data to use (0.0 to 1.0)
    cv_type : str, default='timeseries'
        CV type for preventing data leakage
    random_state : int, optional
        Random seed

    Examples
    --------
    >>> evaluator = MultiFidelityEvaluator(
    ...     data=train_data,
    ...     outcome_col='target',
    ...     model_spec=linear_reg(),
    ...     metric='rmse',
    ...     fidelity_levels=[
    ...         {'cv_folds': 2, 'data_fraction': 0.3},  # Fast but noisy
    ...         {'cv_folds': 3, 'data_fraction': 0.5},  # Medium
    ...         {'cv_folds': 5, 'data_fraction': 1.0},  # Full accuracy
    ...     ]
    ... )
    >>> fitness_fn = evaluator.create_fitness_function(fidelity=0)  # Low fidelity
    >>> fitness_fn = evaluator.create_fitness_function(fidelity=2)  # High fidelity

    References
    ----------
    Pilát, M., & Neruda, R. (2014). Surrogate-assisted parallel
        evolution for expensive optimization.
    """

    def __init__(
        self,
        data: pd.DataFrame,
        outcome_col: str,
        model_spec,
        metric: Union[str, Callable] = "rmse",
        maximize: bool = False,
        fidelity_levels: Optional[List[Dict[str, Any]]] = None,
        cv_type: str = "timeseries",
        random_state: Optional[int] = None,
    ):
        self.data = data
        self.outcome_col = outcome_col
        self.model_spec = model_spec
        self.metric = metric
        self.maximize = maximize
        self.cv_type = cv_type
        self.random_state = random_state

        # Default fidelity levels if not provided
        if fidelity_levels is None:
            self.fidelity_levels = [
                {"cv_folds": 2, "data_fraction": 0.3},  # Level 0: Fast
                {"cv_folds": 3, "data_fraction": 0.5},  # Level 1: Medium
                {"cv_folds": 5, "data_fraction": 1.0},  # Level 2: Full
            ]
        else:
            self.fidelity_levels = fidelity_levels

        self.n_levels = len(self.fidelity_levels)
        self.current_fidelity_ = 0

        # Extract feature names
        self.feature_names = [c for c in data.columns if c != outcome_col]

        # Track evaluations at each fidelity
        self._eval_counts = [0] * self.n_levels
        self._eval_times = [0.0] * self.n_levels

    def _get_data_for_fidelity(self, fidelity: int) -> pd.DataFrame:
        """
        Get training data subset for given fidelity level.

        Parameters
        ----------
        fidelity : int
            Fidelity level index

        Returns
        -------
        data : pd.DataFrame
            Training data (possibly subsampled)
        """
        level = self.fidelity_levels[fidelity]
        fraction = level.get("data_fraction", 1.0)

        if fraction >= 1.0:
            return self.data

        n_samples = max(10, int(len(self.data) * fraction))

        if self.cv_type in ("timeseries", "blocked"):
            # For time series, take first n_samples to maintain temporal order
            return self.data.iloc[:n_samples].copy()
        else:
            # For non-time-series, random sample
            if self.random_state is not None:
                return self.data.sample(n=n_samples, random_state=self.random_state)
            else:
                return self.data.sample(n=n_samples)

    def _get_evaluator_for_fidelity(self, fidelity: int) -> ModelFitnessEvaluator:
        """
        Create a ModelFitnessEvaluator for given fidelity level.

        Parameters
        ----------
        fidelity : int
            Fidelity level index

        Returns
        -------
        evaluator : ModelFitnessEvaluator
            Configured evaluator
        """
        level = self.fidelity_levels[fidelity]
        data = self._get_data_for_fidelity(fidelity)

        return ModelFitnessEvaluator(
            data=data,
            outcome_col=self.outcome_col,
            model_spec=self.model_spec,
            metric=self.metric,
            maximize=self.maximize,
            cv_folds=level.get("cv_folds", 5),
            cv_type=self.cv_type,
            random_state=self.random_state,
        )

    def evaluate_features(
        self, feature_indices: np.ndarray, fidelity: Optional[int] = None
    ) -> float:
        """
        Evaluate feature subset at given fidelity level.

        Parameters
        ----------
        feature_indices : np.ndarray
            Binary array indicating which features to include
        fidelity : int, optional
            Fidelity level (defaults to current_fidelity_)

        Returns
        -------
        fitness : float
            Fitness score
        """
        import time

        if fidelity is None:
            fidelity = self.current_fidelity_

        fidelity = min(fidelity, self.n_levels - 1)

        start_time = time.time()
        evaluator = self._get_evaluator_for_fidelity(fidelity)
        fitness = evaluator.evaluate_features(feature_indices)
        elapsed = time.time() - start_time

        self._eval_counts[fidelity] += 1
        self._eval_times[fidelity] += elapsed

        return fitness

    def create_fitness_function(
        self, fidelity: Optional[int] = None
    ) -> Callable[[np.ndarray], float]:
        """
        Create fitness function for given fidelity level.

        Parameters
        ----------
        fidelity : int, optional
            Fidelity level (defaults to current_fidelity_)

        Returns
        -------
        fitness_fn : Callable
            Fitness function for GA
        """
        if fidelity is None:
            fidelity = self.current_fidelity_

        def fitness_fn(chromosome: np.ndarray) -> float:
            return self.evaluate_features(chromosome, fidelity=fidelity)

        return fitness_fn

    def set_fidelity(self, fidelity: int) -> None:
        """
        Set current fidelity level.

        Parameters
        ----------
        fidelity : int
            Fidelity level (0 to n_levels-1)
        """
        self.current_fidelity_ = min(max(0, fidelity), self.n_levels - 1)

    def increase_fidelity(self) -> bool:
        """
        Increase fidelity level by one.

        Returns
        -------
        success : bool
            True if fidelity was increased, False if already at max
        """
        if self.current_fidelity_ < self.n_levels - 1:
            self.current_fidelity_ += 1
            return True
        return False

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get evaluation statistics.

        Returns
        -------
        stats : Dict[str, Any]
            Statistics including eval counts and times per fidelity level
        """
        total_evals = sum(self._eval_counts)
        total_time = sum(self._eval_times)

        # Estimate savings vs all high-fidelity
        if self._eval_counts[-1] > 0 and self._eval_times[-1] > 0:
            high_fidelity_time_per_eval = self._eval_times[-1] / self._eval_counts[-1]
            hypothetical_full_time = total_evals * high_fidelity_time_per_eval
            savings_ratio = (
                1.0 - (total_time / hypothetical_full_time) if hypothetical_full_time > 0 else 0.0
            )
        else:
            savings_ratio = 0.0

        return {
            "current_fidelity": self.current_fidelity_,
            "n_levels": self.n_levels,
            "eval_counts": self._eval_counts.copy(),
            "eval_times": self._eval_times.copy(),
            "total_evaluations": total_evals,
            "total_time": total_time,
            "estimated_savings_ratio": savings_ratio,
            "fidelity_levels": self.fidelity_levels,
        }


def create_multi_fidelity_fitness(
    data: pd.DataFrame,
    outcome_col: str,
    model_spec,
    metric: Union[str, Callable] = "rmse",
    maximize: bool = False,
    n_fidelity_levels: int = 3,
    cv_type: str = "timeseries",
    random_state: Optional[int] = None,
) -> MultiFidelityEvaluator:
    """
    Convenience function to create a multi-fidelity evaluator.

    Creates default fidelity levels based on n_fidelity_levels:
    - Level 0: 2 CV folds, 30% data (fast, noisy)
    - Level 1: 3 CV folds, 50% data (medium)
    - Level 2: 5 CV folds, 100% data (accurate)

    Parameters
    ----------
    data : pd.DataFrame
        Training data
    outcome_col : str
        Outcome column name
    model_spec : ModelSpec
        Model specification
    metric : str or Callable
        Metric to optimize
    maximize : bool
        Whether to maximize metric
    n_fidelity_levels : int, default=3
        Number of fidelity levels (2-5)
    cv_type : str, default='timeseries'
        CV type
    random_state : int, optional
        Random seed

    Returns
    -------
    evaluator : MultiFidelityEvaluator
        Configured multi-fidelity evaluator

    Examples
    --------
    >>> evaluator = create_multi_fidelity_fitness(
    ...     data=train_data,
    ...     outcome_col='target',
    ...     model_spec=linear_reg(),
    ...     metric='rmse',
    ...     n_fidelity_levels=3
    ... )
    >>>
    >>> # Use in GA with increasing fidelity
    >>> ga = GeneticAlgorithm(
    ...     n_features=10,
    ...     fitness_function=evaluator.create_fitness_function(fidelity=0)
    ... )
    >>> best, fitness, _ = ga.evolve()
    >>>
    >>> # Re-evaluate best at highest fidelity
    >>> final_fitness = evaluator.evaluate_features(best, fidelity=2)
    """
    # Generate fidelity levels
    n_levels = max(2, min(5, n_fidelity_levels))

    if n_levels == 2:
        levels = [
            {"cv_folds": 2, "data_fraction": 0.4},
            {"cv_folds": 5, "data_fraction": 1.0},
        ]
    elif n_levels == 3:
        levels = [
            {"cv_folds": 2, "data_fraction": 0.3},
            {"cv_folds": 3, "data_fraction": 0.5},
            {"cv_folds": 5, "data_fraction": 1.0},
        ]
    elif n_levels == 4:
        levels = [
            {"cv_folds": 2, "data_fraction": 0.25},
            {"cv_folds": 2, "data_fraction": 0.4},
            {"cv_folds": 3, "data_fraction": 0.6},
            {"cv_folds": 5, "data_fraction": 1.0},
        ]
    else:  # n_levels == 5
        levels = [
            {"cv_folds": 2, "data_fraction": 0.2},
            {"cv_folds": 2, "data_fraction": 0.35},
            {"cv_folds": 3, "data_fraction": 0.5},
            {"cv_folds": 4, "data_fraction": 0.75},
            {"cv_folds": 5, "data_fraction": 1.0},
        ]

    return MultiFidelityEvaluator(
        data=data,
        outcome_col=outcome_col,
        model_spec=model_spec,
        metric=metric,
        maximize=maximize,
        fidelity_levels=levels,
        cv_type=cv_type,
        random_state=random_state,
    )
