"""
Genetic algorithm-based feature selection step.

This step uses genetic algorithms to optimize feature selection based on
model performance and optional statistical constraints.
"""

from dataclasses import dataclass, field, replace
from typing import Optional, Union, List, Callable, Dict, Any
import pandas as pd
import numpy as np

from py_recipes.utils import (
    GeneticAlgorithm,
    GAConfig,
    create_model_fitness_evaluator,
    create_raw_fitness_evaluator,
    create_constrained_fitness_function,
)
from py_recipes.utils.model_fitness import RawFitnessEvaluator
from py_recipes.utils.nsga2 import NSGAII, NSGA2Config


@dataclass
class StepSelectGeneticAlgorithm:
    """
    Select features using genetic algorithm optimization.

    This step uses a genetic algorithm to find an optimal subset of features
    that maximizes model performance while optionally satisfying statistical
    constraints (p-value significance, coefficient stability, multicollinearity, etc.).

    Note: Constraints are implemented as soft penalties, not hard filters. The GA
    penalizes solutions that violate constraints but may still select them if the
    performance benefit outweighs the penalty. For strict enforcement, increase
    penalty_scale or use post-selection filtering.

    The implementation supports both single-objective optimization (standard GA) and
    multi-objective optimization via NSGA-II. It also supports ensemble mode where
    multiple GA runs are combined for more robust feature selection.

    Parameters
    ----------
    outcome : str
        Name of the outcome variable
    model : ModelSpec
        Parsnip model specification to use for fitness evaluation
    columns : selector, optional
        Which columns to consider for selection. If None, uses all numeric predictors
    metric : str or Callable, default='rmse'
        Metric to optimize. Built-in options: 'rmse', 'mae', 'mape', 'smape',
        'r_squared', 'adjusted_r_squared', 'accuracy', 'f1', 'precision', 'recall',
        'auc_roc', 'log_loss', 'brier_score'. Can also be a callable with signature
        ``f(y_true, y_pred) -> float``.
    maximize : bool, default=False
        Whether to maximize metric (True for R², accuracy) or minimize (False for RMSE, MAE)
    top_n : int, optional
        Exact number of features to select. If None, GA determines optimal number.
        When specified, uses contribution-based (drop-one ablation) ranking to select
        the top_n most important features from the GA solution.
    min_features : int, default=1
        Minimum number of features that must be selected
    max_features : int, optional
        Maximum number of features allowed. Alternative to top_n for soft constraint.
        If both top_n and max_features are specified, top_n takes precedence.
    constraints : dict, default={}
        Statistical constraints to apply. Keys can be:
        - 'p_value': {'max': 0.05, 'method': 'bonferroni'/'fdr_bh'/'none'}
        - 'coef_stability': {'min': 0.7, 'method': 'correlation'/'cv', 'cv_folds': 5}
        - 'vif': {'max': 5.0, 'exclude_if_exceeded': True/False}
        - 'effect_size': {'min': 0.1, 'method': 'cohens_f2'}
        - 'outcome_correlation': {'min': 0.1, 'method': 'pearson'/'spearman'/'kendall'}
    mandatory_features : list, default=[]
        Features that must always be included in the selection
    forbidden_features : list, default=[]
        Features that must never be included in the selection
    feature_costs : dict, default={}
        Cost associated with each feature (e.g., computational cost, acquisition cost).
        Used with cost_weight or NSGA-II 'cost' objective.
    max_total_cost : float, optional
        Maximum total cost of selected features
    cost_weight : float, default=0.0
        Weight for cost penalty in fitness function (0.0 = ignore cost)
    sparsity_weight : float, default=0.0
        Weight for sparsity penalty in fitness function (0.0 = no sparsity preference)
    warm_start : None, str, or ndarray, default=None
        Initial population seeding strategy:
        - None: Random initialization
        - 'importance': Seed with high-importance features (requires model with feature_importances_)
        - 'low_correlation': Seed with low inter-correlation features
        - ndarray: Custom binary chromosome array for seeding
    population_size : int, default=50
        GA population size. For NSGA-II, must be even number.
    generations : int, default=100
        Maximum number of GA generations
    mutation_rate : float, default=0.1
        Probability of bit-flip mutation per gene
    crossover_rate : float, default=0.8
        Probability of crossover between parent pairs
    elitism : float, default=0.1
        Proportion of top individuals to preserve unchanged
    tournament_size : int, default=3
        Number of individuals in tournament selection
    crossover_method : str, default='single_point'
        Crossover operator: 'single_point', 'two_point', or 'uniform'
    selection_method : str, default='tournament'
        Parent selection method: 'tournament', 'roulette', or 'rank'
    initial_selection_rate : float, default=0.5
        Initial probability of feature selection when generating random chromosomes
    cv_folds : int, default=5
        Number of cross-validation folds for fitness evaluation
    cv_type : str, default='timeseries'
        Type of cross-validation: 'timeseries' (default), 'blocked', or 'kfold'.
        IMPORTANT: 'timeseries' is default to prevent temporal data leakage.
        Only use 'kfold' for non-time-series data.
    cv_gap : int, default=0
        Gap between train and test sets for 'blocked' cv_type.
    convergence_threshold : float, default=1e-4
        Minimum fitness improvement required to continue evolution
    convergence_patience : int, default=10
        Number of generations without improvement before early stopping
    adaptive_mutation : bool, default=False
        Dynamically adjust mutation rate based on population diversity
    adaptive_crossover : bool, default=False
        Dynamically adjust crossover rate based on population diversity
    relax_constraints_after : int, optional
        Generation after which to begin relaxing statistical constraints.
        Useful when constraints are too strict for convergence.
    relaxation_rate : float, default=0.05
        Rate at which constraints are relaxed per generation (after relax_constraints_after)
    n_jobs : int, default=1
        Number of parallel jobs for fitness evaluation. -1 uses all cores.
    cache_fitness : bool, default=True
        Cache fitness evaluations for duplicate chromosomes to avoid redundant computation.
        Significantly improves performance when population has similar individuals.
    n_ensemble : int, default=1
        Number of GA runs with different random seeds for ensemble mode.
        Ensemble mode combines multiple runs for more robust feature selection.
    ensemble_strategy : str, default='voting'
        Strategy for combining ensemble results:
        - 'voting': Select features appearing in >= threshold proportion of runs
        - 'frequency': Same as voting
        - 'union': Select features appearing in any run
        - 'intersection': Select only features appearing in all runs
    ensemble_threshold : float, default=0.5
        Threshold for voting/frequency strategies (proportion of runs)
    maintain_diversity : bool, default=False
        Use fitness sharing to maintain population diversity
    diversity_threshold : float, default=0.3
        Minimum diversity threshold when maintain_diversity=True
    fitness_sharing_sigma : float, default=0.5
        Sharing radius for fitness sharing (niche radius)
    use_nsga2 : bool, default=False
        Use NSGA-II multi-objective optimization instead of single-objective GA.
        Incompatible with ensemble mode (n_ensemble > 1).
    nsga2_objectives : list, default=['performance', 'sparsity']
        Objectives for NSGA-II optimization:
        - 'performance': Model performance metric
        - 'sparsity': Number of features (fewer is better)
        - 'cost': Total feature cost (requires feature_costs)
    nsga2_selection_method : str, default='knee_point'
        Method for selecting final solution from Pareto front:
        - 'knee_point': Solution at knee of Pareto curve (best trade-off)
        - 'min_features': Solution with fewest features
        - 'best_performance': Solution with best model performance
        - 'index': Select by index (use nsga2_selection_index)
    nsga2_selection_index : int, default=0
        Pareto front index when nsga2_selection_method='index'
    nan_handling : str, default='error'
        How to handle NaN values in data:
        - 'error': Raise ValueError if NaNs detected
        - 'drop': Drop rows containing NaN values
        - 'impute': Impute NaNs with column medians
    random_state : int, optional
        Random seed for reproducibility. Uses isolated RandomState to avoid
        affecting global numpy state.
    verbose : bool, default=False
        Print GA progress during optimization
    skip : bool, default=False
        Skip this step during recipe preparation
    id : str, optional
        Unique identifier for this step

    Attributes
    ----------
    _selected_features : list
        Names of selected features after prep()
    _ga_history : list
        Fitness history across generations
    _final_fitness : float
        Final best fitness value
    _converged : bool
        Whether GA converged early
    _pareto_front : ndarray
        Pareto front solutions (only with use_nsga2=True)
    _pareto_objectives : ndarray
        Objective values for Pareto front solutions

    Methods
    -------
    prep(data)
        Run GA optimization and identify selected features
    bake(data)
        Transform data to include only selected features
    plot_convergence()
        Plot fitness convergence over generations
    plot_pareto_front()
        Plot Pareto front (only with use_nsga2=True)

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_select_genetic_algorithm
    >>> from py_parsnip import linear_reg
    >>>
    >>> # Basic usage: Select top 10 features optimizing RMSE
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     metric='rmse',
    ...     top_n=10
    ... )
    >>>
    >>> # With statistical constraints
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     metric='rmse',
    ...     top_n=15,
    ...     constraints={
    ...         'p_value': {'max': 0.05, 'method': 'bonferroni'},
    ...         'vif': {'max': 5.0, 'exclude_if_exceeded': True},
    ...         'coef_stability': {'min': 0.7, 'method': 'correlation'}
    ...     },
    ...     cv_folds=5,
    ...     verbose=True
    ... )
    >>>
    >>> # Multi-objective optimization with NSGA-II
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     metric='rmse',
    ...     use_nsga2=True,
    ...     nsga2_objectives=['performance', 'sparsity', 'cost'],
    ...     nsga2_selection_method='knee_point',
    ...     feature_costs={'feature1': 1.0, 'feature2': 2.0},
    ...     population_size=50,
    ...     generations=100
    ... )
    >>>
    >>> # Custom metric function
    >>> def custom_metric(y_true, y_pred):
    ...     return np.mean(np.abs(y_true - y_pred) / np.abs(y_true))
    >>>
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     metric=custom_metric,
    ...     maximize=False
    ... )
    >>>
    >>> # Time series with ensemble mode
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     metric='rmse',
    ...     cv_type='timeseries',  # Default, preserves temporal order
    ...     n_ensemble=5,          # Run 5 GAs with different seeds
    ...     ensemble_strategy='voting',
    ...     ensemble_threshold=0.6
    ... )
    >>>
    >>> # With blocked CV and gap for time series
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     metric='rmse',
    ...     cv_type='blocked',
    ...     cv_gap=10  # 10-sample gap between train and test
    ... )

    Notes
    -----
    - Uses TimeSeriesSplit by default (cv_type='timeseries') to preserve temporal
      ordering and prevent data leakage in time series applications.
    - The top_n parameter uses contribution-based (drop-one ablation) ranking
      rather than individual feature evaluation, properly accounting for feature
      interactions.
    - Fitness caching is enabled by default (cache_fitness=True) for performance.
    - Random state is isolated using numpy RandomState to avoid affecting global state.
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    model: Any  # ModelSpec type
    columns: Union[None, str, List[str], Callable] = None
    metric: str = "rmse"
    maximize: bool = False
    top_n: Optional[int] = None
    min_features: int = 1  # Minimum features to select
    max_features: Optional[int] = None  # Maximum features (alternative to top_n)
    constraints: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    mandatory_features: List[str] = field(default_factory=list)
    forbidden_features: List[str] = field(default_factory=list)
    feature_costs: Dict[str, float] = field(default_factory=dict)
    max_total_cost: Optional[float] = None
    cost_weight: float = 0.0
    sparsity_weight: float = 0.0
    warm_start: Union[None, str, np.ndarray] = (
        None  # None, "importance", "low_correlation", or custom seeds
    )
    population_size: int = 50
    generations: int = 100
    mutation_rate: float = 0.1
    crossover_rate: float = 0.8
    elitism: float = 0.1
    tournament_size: int = 3
    crossover_method: str = "single_point"  # 'single_point', 'two_point', 'uniform'
    selection_method: str = "tournament"  # 'tournament', 'roulette', 'rank'
    initial_selection_rate: float = 0.5  # Initial probability of feature selection
    cv_folds: int = 5
    cv_type: str = "timeseries"  # 'timeseries' (default), 'blocked', 'kfold'
    cv_gap: int = 0  # Gap for 'blocked' cv_type
    # Time-series CV windowing (time_series_cv-style); see StepSelectShap. When
    # any window control is set, GA fitness uses the standard (non-raw) evaluator
    # so the windowed splitter is honoured.
    cv_initial: Optional[int] = None
    cv_assess: Optional[int] = None
    cv_skip: int = 0
    cv_slice_limit: Optional[int] = None
    cv_window: str = "expanding"
    convergence_threshold: float = 1e-4
    convergence_patience: int = 10
    adaptive_mutation: bool = False
    adaptive_crossover: bool = False
    relax_constraints_after: Optional[int] = None
    relaxation_rate: float = 0.05
    n_jobs: int = 1
    cache_fitness: bool = True  # Cache fitness evaluations for duplicate chromosomes
    use_raw_evaluator: bool = True  # Use fast raw numpy evaluator when possible (6x speedup)
    n_ensemble: int = 1
    ensemble_strategy: str = "voting"
    ensemble_threshold: float = 0.5
    maintain_diversity: bool = False
    diversity_threshold: float = 0.3
    fitness_sharing_sigma: float = 0.5
    use_nsga2: bool = False
    nsga2_objectives: List[str] = field(default_factory=lambda: ["performance", "sparsity"])
    nsga2_selection_method: str = (
        "knee_point"  # "knee_point", "min_features", "best_performance", "index"
    )
    nsga2_selection_index: int = 0  # Used when method="index"
    nan_handling: str = "error"  # 'error', 'drop', 'impute'
    random_state: Optional[int] = None
    verbose: bool = False
    skip: bool = False
    id: Optional[str] = None

    # Prepared state
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _feature_names: List[str] = field(default_factory=list, init=False, repr=False)
    _ga_history: List[float] = field(default_factory=list, init=False, repr=False)
    _final_fitness: float = field(default=0.0, init=False, repr=False)
    _best_chromosome: np.ndarray = field(default=None, init=False, repr=False)
    _converged: bool = field(default=False, init=False, repr=False)
    _n_generations: int = field(default=0, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)
    _ensemble_results: List[Dict[str, Any]] = field(default_factory=list, init=False, repr=False)
    _feature_frequencies: Dict[str, int] = field(default_factory=dict, init=False, repr=False)
    _diversity_history: List[float] = field(default_factory=list, init=False, repr=False)
    _pareto_front: np.ndarray = field(default=None, init=False, repr=False)
    _pareto_objectives: np.ndarray = field(default=None, init=False, repr=False)
    _pareto_indices: List[int] = field(default_factory=list, init=False, repr=False)

    # CP4 RL hook: optional callable invoked with each freshly-instantiated
    # GeneticAlgorithm so a wrapping step (StepSelectGeneticRL) can attach an
    # RL mutation policy / callbacks before evolve() runs. Default None keeps
    # the existing behaviour unchanged.
    _post_ga_init_hook: Optional[Callable[[Any], None]] = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self):
        """Validate parameters."""
        if self.model is None:
            raise ValueError("model parameter is required")

        if self.population_size is not None and self.population_size < 2:
            raise ValueError(f"population_size must be >= 2, got {self.population_size}")
        if self.generations is not None and self.generations < 1:
            raise ValueError(f"generations must be >= 1, got {self.generations}")

        # Feature count validation
        if self.min_features < 1:
            raise ValueError("min_features must be >= 1")

        if self.max_features is not None:
            if self.max_features < self.min_features:
                raise ValueError("max_features must be >= min_features")
            if self.top_n is not None and self.max_features != self.top_n:
                import warnings

                warnings.warn(
                    f"Both top_n ({self.top_n}) and max_features ({self.max_features}) specified. "
                    f"Using top_n for backward compatibility.",
                    UserWarning,
                )

        # GA parameter validation
        if not (0 <= self.mutation_rate <= 1):
            raise ValueError("mutation_rate must be in [0, 1]")

        if not (0 <= self.crossover_rate <= 1):
            raise ValueError("crossover_rate must be in [0, 1]")

        valid_crossover_methods = ["single_point", "two_point", "uniform"]
        if self.crossover_method not in valid_crossover_methods:
            raise ValueError(f"crossover_method must be one of {valid_crossover_methods}")

        valid_selection_methods = ["tournament", "roulette", "rank", "sus"]
        if self.selection_method not in valid_selection_methods:
            raise ValueError(f"selection_method must be one of {valid_selection_methods}")

        if not (0 < self.initial_selection_rate <= 1):
            raise ValueError("initial_selection_rate must be in (0, 1]")

        if not (0 <= self.elitism <= 1):
            raise ValueError("elitism must be in [0, 1]")

        if self.top_n is not None and self.top_n < 1:
            raise ValueError("top_n must be >= 1")

        if self.n_ensemble < 1:
            raise ValueError("n_ensemble must be >= 1")

        valid_strategies = ["voting", "frequency", "union", "intersection"]
        if self.ensemble_strategy not in valid_strategies:
            raise ValueError(f"ensemble_strategy must be one of {valid_strategies}")

        if not (0 < self.ensemble_threshold <= 1.0):
            raise ValueError("ensemble_threshold must be in (0, 1]")

        # Diversity maintenance validation
        if not (0 <= self.diversity_threshold <= 1):
            raise ValueError("diversity_threshold must be in [0, 1]")

        if self.fitness_sharing_sigma <= 0:
            raise ValueError("fitness_sharing_sigma must be > 0")

        valid_nan_handling = ["error", "drop", "impute"]
        if self.nan_handling not in valid_nan_handling:
            raise ValueError(
                f"nan_handling must be one of {valid_nan_handling}, got '{self.nan_handling}'"
            )

        if self.use_nsga2:
            if len(self.nsga2_objectives) < 2:
                raise ValueError("NSGA-II requires at least 2 objectives")

            # NSGA-II requires even population size
            if self.population_size % 2 != 0:
                raise ValueError(
                    f"NSGA-II requires even population_size, got {self.population_size}. "
                    f"Consider using {self.population_size + 1}."
                )

            if self.population_size < 4:
                raise ValueError("NSGA-II requires population_size >= 4")

            valid_objectives = ["performance", "sparsity", "cost"]
            for obj in self.nsga2_objectives:
                if obj not in valid_objectives:
                    raise ValueError(
                        f"nsga2_objectives must be from {valid_objectives}, got '{obj}'"
                    )

            if "cost" in self.nsga2_objectives and not self.feature_costs:
                raise ValueError(
                    "nsga2_objectives includes 'cost' but feature_costs is not provided"
                )

            valid_methods = ["knee_point", "min_features", "best_performance", "index"]
            if self.nsga2_selection_method not in valid_methods:
                raise ValueError(f"nsga2_selection_method must be one of {valid_methods}")

            if self.nsga2_selection_method == "index" and self.nsga2_selection_index < 0:
                raise ValueError("nsga2_selection_index must be >= 0")

            if self.n_ensemble > 1:
                raise ValueError(
                    "Ensemble mode (n_ensemble > 1) is not compatible with NSGA-II (use_nsga2=True)"
                )

    def prep(self, data: pd.DataFrame, training: bool = True):
        """
        Prepare the step by running genetic algorithm to select features.

        Parameters
        ----------
        data : pd.DataFrame
            Training data
        training : bool, default=True
            Whether this is training mode

        Returns
        -------
        prepared_step : StepSelectGeneticAlgorithm
            Prepared step with selected features
        """
        if self.skip or not training:
            return self

        # Warn when the user opts into shuffled k-fold for GA fitness evaluation:
        # on time-ordered data this lets future observations inform earlier folds
        # (look-ahead leakage). Default cv_type='timeseries' is safe.
        if str(getattr(self, "cv_type", "timeseries")).lower() == "kfold":
            from py_recipes.utils.cv_utils import warn_non_timeseries_cv

            warn_non_timeseries_cv(
                "StepSelectGeneticAlgorithm",
                detail="GA fitness is evaluated with shuffled K-fold; use "
                "cv_type='timeseries' (default) or 'blocked' for time series.",
            )

        # Validate outcome exists
        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        # Resolve columns to consider
        if self.columns is None:
            # Use all columns except outcome
            candidate_cols = [c for c in data.columns if c != self.outcome]
        elif isinstance(self.columns, str):
            candidate_cols = [self.columns]
        elif callable(self.columns):
            candidate_cols = self.columns(data)
        else:
            candidate_cols = list(self.columns)

        # Remove outcome if accidentally included
        candidate_cols = [c for c in candidate_cols if c != self.outcome]

        # Filter to numeric columns only
        numeric_cols = data[candidate_cols].select_dtypes(include=[np.number]).columns.tolist()

        if len(numeric_cols) == 0:
            raise ValueError("No numeric columns to select from after resolving selector")

        # Validate top_n against available features
        if self.top_n is not None and self.top_n > len(numeric_cols):
            import warnings

            warnings.warn(
                f"top_n ({self.top_n}) exceeds available features ({len(numeric_cols)}). "
                f"Will select all {len(numeric_cols)} features.",
                UserWarning,
            )

        # Validate minimum sample size for cross-validation
        min_samples_per_fold = 5  # Minimum samples needed per CV fold
        min_required_samples = min_samples_per_fold * self.cv_folds
        if len(data) < min_required_samples:
            raise ValueError(
                f"Insufficient data for {self.cv_folds}-fold CV. "
                f"Need at least {min_required_samples} samples (5 per fold), got {len(data)}. "
                f"Reduce cv_folds or provide more data."
            )

        # Warn about high feature-to-sample ratio
        max_features_ratio = 0.5  # Features shouldn't exceed 50% of samples
        if len(numeric_cols) > len(data) * max_features_ratio:
            import warnings

            warnings.warn(
                f"High feature-to-sample ratio: {len(numeric_cols)} features vs {len(data)} samples. "
                f"This may lead to overfitting. Consider reducing features or increasing samples.",
                UserWarning,
            )

        # Handle missing values based on nan_handling parameter
        cols_to_check = [self.outcome] + numeric_cols
        nan_counts = data[cols_to_check].isna().sum()
        total_nans = nan_counts.sum()

        if total_nans > 0:
            cols_with_nan = nan_counts[nan_counts > 0].index.tolist()

            if self.nan_handling == "error":
                raise ValueError(
                    f"Found NaN values in columns: {cols_with_nan}. "
                    f"Total NaN count: {total_nans}. "
                    f"Set nan_handling='drop' to remove rows with NaN, "
                    f"or nan_handling='impute' to fill with median."
                )
            elif self.nan_handling == "drop":
                original_len = len(data)
                data = data.dropna(subset=cols_to_check).copy()
                dropped = original_len - len(data)
                if self.verbose:
                    print(
                        f"  Dropped {dropped} rows with NaN values ({dropped/original_len*100:.1f}%)"
                    )
                # Re-validate sample size after dropping
                min_required_samples = 5 * self.cv_folds
                if len(data) < min_required_samples:
                    raise ValueError(
                        f"After dropping NaN rows, only {len(data)} samples remain. "
                        f"Need at least {min_required_samples} for {self.cv_folds}-fold CV."
                    )
            elif self.nan_handling == "impute":
                from sklearn.impute import SimpleImputer

                imputer = SimpleImputer(strategy="median")
                data = data.copy()
                data[numeric_cols] = imputer.fit_transform(data[numeric_cols])
                # For outcome, use median as well
                if data[self.outcome].isna().any():
                    data[self.outcome] = data[self.outcome].fillna(data[self.outcome].median())
                if self.verbose:
                    print(f"  Imputed {total_nans} NaN values with median")

        # The fitness evaluators fit the model on every column of the data they
        # receive (the raw evaluator maps chromosome bits onto all numeric
        # columns), so hand them ONLY the outcome plus the resolved numeric
        # candidates. This honours ``columns=`` (chromosome bit i == numeric_cols[i])
        # and keeps datetime / string / id columns out of the model inputs; those
        # columns pass through ``bake`` unchanged.
        data = data[[self.outcome] + numeric_cols]

        # Fitness evaluation calls ``model.fit(data, formula)``, which is the
        # parsnip ModelSpec contract. A bare sklearn estimator would receive the
        # formula string as ``y`` and fail on every chromosome.
        if not hasattr(self.model, "model_type"):
            raise TypeError(
                "step_select_genetic_algorithm() requires a parsnip ModelSpec "
                "(e.g. linear_reg(), rand_forest().set_mode('regression')) as "
                f"model=, got {type(self.model).__name__}."
            )

        if self.verbose:
            print(f"Genetic Algorithm Feature Selection")
            print(f"  Candidate features: {len(numeric_cols)}")
            model_name = getattr(self.model, "model_type", type(self.model).__name__)
            print(f"  Model: {model_name}")
            print(f"  Metric: {self.metric} ({'maximize' if self.maximize else 'minimize'})")
            print(f"  Constraints: {len(self.constraints)}")
            print(f"  Population size: {self.population_size}")
            print(f"  Max generations: {self.generations}")
            print()

        # Create fitness function
        # Use raw evaluator for ~6x speedup when possible (sklearn-compatible
        # models with no constraints needing coefficient access)
        # Windowed time-series CV is only honoured by the standard evaluator, so
        # bypass the raw fast path when any windowing control is set.
        _window_requested = bool(
            getattr(self, "cv_initial", None)
            or getattr(self, "cv_assess", None)
            or getattr(self, "cv_slice_limit", None)
            or getattr(self, "cv_skip", 0)
        )
        _using_raw = False
        if (
            self.use_raw_evaluator
            and not _window_requested
            and isinstance(self.metric, str)
            and len(self.constraints) == 0
            and RawFitnessEvaluator.supports_model(self.model)
        ):
            try:
                base_fitness_fn = create_raw_fitness_evaluator(
                    data=data,
                    outcome_col=self.outcome,
                    model_spec=self.model,
                    metric=self.metric,
                    maximize=self.maximize,
                    cv_folds=self.cv_folds,
                    cv_type=self.cv_type,
                    cv_gap=self.cv_gap,
                    random_state=self.random_state,
                )
                _using_raw = True
                if self.verbose:
                    print("  Using raw sklearn evaluator (fast mode)")
            except (ImportError, ValueError):
                # Fall back to standard evaluator if raw fails (e.g., missing dependency)
                base_fitness_fn = create_model_fitness_evaluator(
                    data=data,
                    outcome_col=self.outcome,
                    model_spec=self.model,
                    metric=self.metric,
                    maximize=self.maximize,
                    cv_folds=self.cv_folds,
                    cv_type=self.cv_type,
                    cv_gap=self.cv_gap,
                    cv_initial=getattr(self, "cv_initial", None),
                    cv_assess=getattr(self, "cv_assess", None),
                    cv_skip=getattr(self, "cv_skip", 0),
                    cv_slice_limit=getattr(self, "cv_slice_limit", None),
                    cv_window=getattr(self, "cv_window", "expanding"),
                    random_state=self.random_state,
                )
        else:
            base_fitness_fn = create_model_fitness_evaluator(
                data=data,
                outcome_col=self.outcome,
                model_spec=self.model,
                metric=self.metric,
                maximize=self.maximize,
                cv_folds=self.cv_folds,
                cv_type=self.cv_type,
                cv_gap=self.cv_gap,
                cv_initial=getattr(self, "cv_initial", None),
                cv_assess=getattr(self, "cv_assess", None),
                cv_skip=getattr(self, "cv_skip", 0),
                cv_slice_limit=getattr(self, "cv_slice_limit", None),
                cv_window=getattr(self, "cv_window", "expanding"),
                random_state=self.random_state,
            )

        # Add constraints if specified
        if len(self.constraints) > 0:
            # Create relaxation factor getter if relaxation is enabled
            current_generation = [0]  # Mutable to allow updates from nested function

            def get_relaxation_factor():
                """Compute relaxation factor based on current generation."""
                if self.relax_constraints_after is None:
                    return 1.0  # No relaxation

                gen = current_generation[0]
                if gen < self.relax_constraints_after:
                    return 1.0  # Full constraint strength

                # Linear relaxation after threshold
                generations_since_relax = gen - self.relax_constraints_after
                relaxation_factor = max(0.0, 1.0 - (generations_since_relax * self.relaxation_rate))
                return relaxation_factor

            # Store current_generation reference so GA can update it
            self._current_generation = current_generation

            fitness_fn = create_constrained_fitness_function(
                data=data,
                outcome_col=self.outcome,
                feature_names=numeric_cols,
                model_spec=self.model,
                base_fitness_fn=base_fitness_fn,
                constraints=self.constraints,
                relaxation_factor_getter=get_relaxation_factor,
            )
        else:
            fitness_fn = base_fitness_fn
            self._current_generation = None  # No constraints, no relaxation

        # Map mandatory and forbidden features to indices
        mandatory_indices = [
            numeric_cols.index(f) for f in self.mandatory_features if f in numeric_cols
        ]
        forbidden_indices = [
            numeric_cols.index(f) for f in self.forbidden_features if f in numeric_cols
        ]

        # Create cost array if specified
        cost_array = None
        if self.feature_costs:
            cost_array = np.array([self.feature_costs.get(f, 0.0) for f in numeric_cols])

        # Wrap fitness function with cost and sparsity penalties if needed
        if self.cost_weight > 0 or self.sparsity_weight > 0:
            base_fitness = fitness_fn

            def enhanced_fitness(chromosome):
                fitness = base_fitness(chromosome)

                # Add cost penalty
                if self.cost_weight > 0 and cost_array is not None:
                    total_cost = np.sum(chromosome * cost_array)
                    if self.max_total_cost and total_cost > self.max_total_cost:
                        # Heavy penalty for exceeding budget
                        fitness -= (total_cost - self.max_total_cost) * self.cost_weight * 10
                    else:
                        # Soft penalty proportional to cost
                        fitness -= total_cost * self.cost_weight

                # Add sparsity penalty (prefer fewer features)
                if self.sparsity_weight > 0:
                    n_selected = np.sum(chromosome)
                    sparsity_penalty = (n_selected / len(chromosome)) * self.sparsity_weight
                    fitness -= sparsity_penalty

                return fitness

            fitness_fn = enhanced_fitness

        # Configure GA
        ga_config = GAConfig(
            population_size=self.population_size,
            generations=self.generations,
            mutation_rate=self.mutation_rate,
            crossover_rate=self.crossover_rate,
            elitism=self.elitism,
            tournament_size=self.tournament_size,
            crossover_method=self.crossover_method,
            selection_method=self.selection_method,
            initial_selection_rate=self.initial_selection_rate,
            min_features=self.min_features,
            max_features=self.max_features,
            convergence_threshold=self.convergence_threshold,
            convergence_patience=self.convergence_patience,
            adaptive_mutation=self.adaptive_mutation,
            adaptive_crossover=self.adaptive_crossover,
            n_jobs=self.n_jobs,
            cache_fitness=self.cache_fitness,
            maintain_diversity=self.maintain_diversity,
            diversity_threshold=self.diversity_threshold,
            fitness_sharing_sigma=self.fitness_sharing_sigma,
            random_state=self.random_state,
            verbose=self.verbose,
        )

        # Generate seed chromosomes if warm start is enabled
        seed_chromosomes = None
        if self.warm_start is not None:
            from py_recipes.utils import create_importance_based_seeds, create_low_correlation_seeds

            if isinstance(self.warm_start, str):
                if self.warm_start == "importance":
                    seed_chromosomes = create_importance_based_seeds(
                        data=data,
                        outcome_col=self.outcome,
                        feature_names=numeric_cols,
                        n_seeds=min(10, self.population_size // 2),
                        top_n=self.top_n,
                    )
                elif self.warm_start == "low_correlation":
                    seed_chromosomes = create_low_correlation_seeds(
                        data=data,
                        feature_names=numeric_cols,
                        n_seeds=min(10, self.population_size // 2),
                    )
                else:
                    raise ValueError(
                        f"Invalid warm_start method: '{self.warm_start}'. "
                        "Use 'importance', 'low_correlation', or provide custom seeds."
                    )
            elif isinstance(self.warm_start, np.ndarray):
                seed_chromosomes = self.warm_start
            else:
                raise ValueError(
                    "warm_start must be None, 'importance', 'low_correlation', or np.ndarray"
                )

        # Create generation callback for constraint relaxation
        def update_generation(gen):
            """Update current generation for relaxation."""
            if self._current_generation is not None:
                self._current_generation[0] = gen

        # Check if NSGA-II mode
        if self.use_nsga2:
            # NSGA-II multi-objective optimization
            if self.verbose:
                print(f"\nRunning NSGA-II with objectives: {self.nsga2_objectives}")

            # Create objective functions (using factory functions to avoid closure issues)
            objective_functions = []

            def create_performance_objective(fitness_func, should_maximize):
                """Factory for performance objective."""
                if should_maximize:
                    return lambda chromosome: -fitness_func(chromosome)
                else:
                    return fitness_func

            def create_sparsity_objective():
                """Factory for sparsity objective."""

                def sparsity_obj(chromosome):
                    n_features = np.sum(chromosome)
                    if n_features == 0:
                        return 1000.0  # Large penalty for no features
                    return float(n_features)

                return sparsity_obj

            def create_cost_objective(costs):
                """Factory for cost objective."""

                def cost_obj(chromosome):
                    if costs is not None:
                        total = np.sum(chromosome * costs)
                        if np.sum(chromosome) == 0:
                            return 1000.0  # Penalty for no features
                        return float(total)
                    return 0.0

                return cost_obj

            for obj_name in self.nsga2_objectives:
                if obj_name == "performance":
                    objective_functions.append(
                        create_performance_objective(fitness_fn, self.maximize)
                    )
                elif obj_name == "sparsity":
                    objective_functions.append(create_sparsity_objective())
                elif obj_name == "cost":
                    objective_functions.append(create_cost_objective(cost_array))

            # Configure NSGA-II
            nsga2_config = NSGA2Config(
                population_size=self.population_size,  # Already validated as even in __post_init__
                generations=self.generations,
                mutation_rate=self.mutation_rate,
                crossover_rate=self.crossover_rate,
                tournament_size=self.tournament_size,
                min_features=self.min_features,
                max_features=self.max_features,
                random_state=self.random_state,
                verbose=self.verbose,
            )

            # Run NSGA-II
            nsga2 = NSGAII(
                n_features=len(numeric_cols),
                objective_functions=objective_functions,
                config=nsga2_config,
            )

            pareto_population, pareto_objectives, pareto_indices = nsga2.evolve()

            # Select solution from Pareto front
            if self.nsga2_selection_method == "knee_point":
                # Find knee point (best trade-off)
                selected_idx = self._find_knee_point(pareto_objectives)
            elif self.nsga2_selection_method == "min_features":
                # Select solution with fewest features
                feature_counts = np.sum(pareto_population, axis=1)
                selected_idx = np.argmin(feature_counts)
            elif self.nsga2_selection_method == "best_performance":
                # Select solution with best performance (first objective)
                selected_idx = np.argmin(pareto_objectives[:, 0])
            elif self.nsga2_selection_method == "index":
                # Select by index
                selected_idx = min(self.nsga2_selection_index, len(pareto_population) - 1)
            else:
                selected_idx = 0

            best_chromosome = pareto_population[selected_idx]
            selected_indices = np.where(best_chromosome == 1)[0]
            selected_features = [numeric_cols[i] for i in selected_indices]

            # Store Pareto front results
            best_fitness = (
                -pareto_objectives[selected_idx, 0]
                if self.maximize
                else pareto_objectives[selected_idx, 0]
            )
            history = []  # NSGA-II doesn't have single fitness history
            diversity_history = []  # NSGA-II uses crowding distance instead

            # Store for prepared instance
            ensemble_results = []
            feature_frequency = {}
            pareto_front_storage = pareto_population
            pareto_objectives_storage = pareto_objectives
            pareto_indices_storage = pareto_indices

            if self.verbose:
                print(f"\nNSGA-II Complete:")
                print(f"  Pareto front size: {len(pareto_population)}")
                print(f"  Selected solution index: {selected_idx}")
                print(f"  Selected features: {len(selected_features)}/{len(numeric_cols)}")
                print(f"  Objective values: {pareto_objectives[selected_idx]}")
                print(f"  Features: {selected_features}")

        # Standard GA mode (single run)
        elif self.n_ensemble == 1:
            # Single GA run
            ensemble_results = []
            feature_frequency = {}

            ga = GeneticAlgorithm(
                n_features=len(numeric_cols),
                fitness_function=fitness_fn,
                config=ga_config,
                mandatory_indices=mandatory_indices,
                forbidden_indices=forbidden_indices,
                feature_costs=cost_array,
                max_cost=self.max_total_cost,
                seed_chromosomes=seed_chromosomes,
                generation_callback=update_generation,
            )
            if self._post_ga_init_hook is not None:
                self._post_ga_init_hook(ga)

            best_chromosome, best_fitness, history = ga.evolve()

            # Extract selected features
            selected_indices = np.where(best_chromosome == 1)[0]
            selected_features = [numeric_cols[i] for i in selected_indices]

            # Capture diversity history if enabled
            diversity_history = ga.diversity_history_ if self.maintain_diversity else []

            # Initialize for consistency with other modes
            pareto_front_storage = None
            pareto_objectives_storage = None
            pareto_indices_storage = []
        else:
            # Ensemble mode: run GA multiple times with different seeds (n_ensemble > 1)
            if self.verbose:
                print(f"\nRunning ensemble with {self.n_ensemble} GA instances...")

            ensemble_results = []
            all_selected_features = []
            feature_frequency = {feat: 0 for feat in numeric_cols}

            base_seed = self.random_state if self.random_state is not None else 42

            for run_idx in range(self.n_ensemble):
                # Use different random seed for each run
                run_seed = base_seed + run_idx
                run_config = replace(ga_config, random_state=run_seed)

                if self.verbose:
                    print(f"  [{run_idx + 1}/{self.n_ensemble}] Running GA with seed={run_seed}...")

                ga = GeneticAlgorithm(
                    n_features=len(numeric_cols),
                    fitness_function=fitness_fn,
                    config=run_config,
                    mandatory_indices=mandatory_indices,
                    forbidden_indices=forbidden_indices,
                    feature_costs=cost_array,
                    max_cost=self.max_total_cost,
                    seed_chromosomes=seed_chromosomes,
                    generation_callback=update_generation,
                )
                if self._post_ga_init_hook is not None:
                    self._post_ga_init_hook(ga)

                run_chromosome, run_fitness, run_history = ga.evolve()
                run_indices = np.where(run_chromosome == 1)[0]
                run_features = [numeric_cols[i] for i in run_indices]

                # Store run results
                ensemble_results.append(
                    {
                        "run_idx": run_idx,
                        "seed": run_seed,
                        "chromosome": run_chromosome,
                        "fitness": run_fitness,
                        "history": run_history,
                        "features": run_features,
                        "converged": ga.converged_,
                        "n_generations": ga.n_generations_,
                    }
                )

                all_selected_features.append(set(run_features))

                # Update feature frequencies
                for feat in run_features:
                    feature_frequency[feat] += 1

                if self.verbose:
                    print(f"      Fitness: {run_fitness:.6f}, Features: {len(run_features)}")

            # Aggregate results based on strategy
            if self.ensemble_strategy == "voting":
                # Select features that appear in majority of runs
                threshold_count = int(np.ceil(self.n_ensemble * self.ensemble_threshold))
                selected_features = [
                    feat for feat, count in feature_frequency.items() if count >= threshold_count
                ]

            elif self.ensemble_strategy == "frequency":
                # Select features based on frequency threshold
                threshold_count = int(np.ceil(self.n_ensemble * self.ensemble_threshold))
                selected_features = [
                    feat for feat, count in feature_frequency.items() if count >= threshold_count
                ]

            elif self.ensemble_strategy == "union":
                # Select all features that appear in at least one run
                selected_features = [feat for feat, count in feature_frequency.items() if count > 0]

            elif self.ensemble_strategy == "intersection":
                # Select only features that appear in ALL runs
                selected_features = [
                    feat for feat, count in feature_frequency.items() if count == self.n_ensemble
                ]

            # Use best run's fitness and chromosome for reporting
            best_run = max(ensemble_results, key=lambda x: x["fitness"])
            best_chromosome = best_run["chromosome"]
            best_fitness = best_run["fitness"]
            history = best_run["history"]

            # Aggregate diversity history from all ensemble runs
            if self.maintain_diversity:
                all_diversity_histories = [
                    result.get("diversity_history", [])
                    for result in ensemble_results
                    if result.get("diversity_history")
                ]
                if all_diversity_histories:
                    # Average diversity across runs at each generation
                    max_len = max(len(h) for h in all_diversity_histories)
                    diversity_history = []
                    for gen in range(max_len):
                        gen_values = [h[gen] for h in all_diversity_histories if gen < len(h)]
                        diversity_history.append(np.mean(gen_values))
                else:
                    diversity_history = []
            else:
                diversity_history = []

            # Initialize for consistency with other modes
            pareto_front_storage = None
            pareto_objectives_storage = None
            pareto_indices_storage = []

            if self.verbose:
                print(f"\nEnsemble aggregation ({self.ensemble_strategy}):")
                print(f"  Threshold: {self.ensemble_threshold}")
                print(f"  Selected features: {len(selected_features)}")
                print(
                    f"  Feature frequencies: {sorted(feature_frequency.items(), key=lambda x: x[1], reverse=True)[:10]}"
                )

        # Extract selected features (either single run or ensemble)

        # If top_n is specified, take top N features using contribution-based ranking
        if self.top_n is not None and len(selected_features) > self.top_n:
            selected_features = self._rank_features_by_contribution(
                selected_features=selected_features,
                all_features=numeric_cols,
                fitness_fn=fitness_fn,
                top_n=self.top_n,
                verbose=self.verbose,
            )

        if self.verbose and not self.use_nsga2:
            if self.n_ensemble == 1:
                print(f"\nGA Complete:")
                print(f"  Converged: {ga.converged_}")
                print(f"  Generations: {ga.n_generations_}")
            else:
                print(f"\nGA Ensemble Complete:")
                print(f"  Converged: {best_run['converged']}")
                print(f"  Generations: {best_run['n_generations']}")

            print(f"  Final fitness: {best_fitness:.6f}")
            print(f"  Selected features: {len(selected_features)}/{len(numeric_cols)}")
            print(f"  Features: {selected_features}")

        # Create prepared instance
        prepared = replace(self)
        prepared._selected_features = selected_features
        prepared._feature_names = numeric_cols
        prepared._ga_history = history
        prepared._final_fitness = best_fitness
        prepared._best_chromosome = best_chromosome
        prepared._diversity_history = diversity_history

        if self.use_nsga2:
            prepared._converged = False  # NSGA-II doesn't have convergence
            prepared._n_generations = nsga2.n_generations_
        elif self.n_ensemble == 1:
            prepared._converged = ga.converged_
            prepared._n_generations = ga.n_generations_
        else:
            prepared._converged = best_run["converged"]
            prepared._n_generations = best_run["n_generations"]

        prepared._is_prepared = True
        prepared._ensemble_results = ensemble_results
        prepared._feature_frequencies = feature_frequency
        prepared._pareto_front = pareto_front_storage
        prepared._pareto_objectives = pareto_objectives_storage
        prepared._pareto_indices = pareto_indices_storage

        return prepared

    def _find_knee_point(self, pareto_objectives: np.ndarray) -> int:
        """
        Find knee point in Pareto front (best trade-off solution).

        For 2 objectives: Uses maximum perpendicular distance from the line
        connecting extreme points (standard method).

        For 3+ objectives: Uses the angle-based knee detection method which
        finds the point where the Pareto front "bends" the most. This is
        mathematically correct unlike "closest to origin" which doesn't
        represent the knee point.

        Reference:
            Das (1999) "A closer look at drawbacks of minimizing weighted sums
            of objectives for Pareto set generation in multicriteria
            optimization problems"

        Parameters
        ----------
        pareto_objectives : np.ndarray
            Objective values for Pareto front solutions (n_solutions × n_objectives)

        Returns
        -------
        knee_idx : int
            Index of knee point solution
        """
        if len(pareto_objectives) == 1:
            return 0

        n_solutions, n_objectives = pareto_objectives.shape

        # Normalize objectives to [0, 1] range
        obj_min = np.min(pareto_objectives, axis=0)
        obj_max = np.max(pareto_objectives, axis=0)
        obj_range = obj_max - obj_min
        eps = np.finfo(float).eps
        # Handle zero range (all solutions identical on some objective)
        zero_range_mask = obj_range == 0
        if np.any(zero_range_mask):
            obj_range[zero_range_mask] = 1.0  # avoid division by zero

        normalized_obj = (pareto_objectives - obj_min) / obj_range

        # For 2 objectives: find point with max distance from line
        if n_objectives == 2:
            # Sort by first objective
            sorted_indices = np.argsort(normalized_obj[:, 0])
            sorted_obj = normalized_obj[sorted_indices]

            # Line from first to last point
            p1 = sorted_obj[0]
            p2 = sorted_obj[-1]

            # Calculate line length to check for degenerate case
            line_length = np.linalg.norm(p2 - p1)
            if line_length < eps:
                # All points are effectively identical, return first one
                return sorted_indices[0]

            # Calculate perpendicular distance for each point
            distances = []
            for point in sorted_obj:
                # Distance from point to line (using 2D cross product formula
                # to avoid numpy 2.0 deprecation warning)
                v1 = p2 - p1
                v2 = point - p1
                cross_2d = v1[0] * v2[1] - v1[1] * v2[0]  # 2D cross product
                dist = np.abs(cross_2d) / line_length
                distances.append(dist)

            # Return original index of point with max distance
            max_dist_idx = np.argmax(distances)
            return sorted_indices[max_dist_idx]
        else:
            # For 3+ objectives: use angle-based knee detection
            # The knee point is where the Pareto front "bends" the most
            return self._find_knee_point_multiobj(normalized_obj)

    def _find_knee_point_multiobj(self, normalized_obj: np.ndarray) -> int:
        """
        Find knee point in multi-objective (3+) Pareto front.

        Uses the angle-based method: for each point, calculate the sum of
        angles to its neighbors. The knee point has the maximum sum of angles
        (sharpest bend in the Pareto front).

        For robustness, we use a weighted combination of:
        1. Angle-based score (curvature of front at each point)
        2. Weighted distance from ideal point

        Parameters
        ----------
        normalized_obj : np.ndarray
            Normalized objective values (n_solutions × n_objectives)

        Returns
        -------
        knee_idx : int
            Index of knee point solution
        """
        n_solutions = len(normalized_obj)

        if n_solutions <= 2:
            # Not enough points for angle calculation
            # Use weighted distance from ideal (origin in normalized space)
            weights = np.ones(normalized_obj.shape[1]) / normalized_obj.shape[1]
            weighted_dist = np.sum(normalized_obj * weights, axis=1)
            return int(np.argmin(weighted_dist))

        # Calculate angle-based score for each point
        # Higher score = sharper bend = more likely knee point
        angle_scores = np.zeros(n_solutions)

        for i in range(n_solutions):
            point = normalized_obj[i]

            # Find k nearest neighbors for angle calculation
            k = min(6, n_solutions - 1)  # Use 6 neighbors or less
            distances = np.linalg.norm(normalized_obj - point, axis=1)
            distances[i] = np.inf  # Exclude self

            neighbor_indices = np.argsort(distances)[:k]

            # Calculate angles between vectors from point to neighbors
            angles = []
            for j in range(len(neighbor_indices)):
                for l in range(j + 1, len(neighbor_indices)):
                    v1 = normalized_obj[neighbor_indices[j]] - point
                    v2 = normalized_obj[neighbor_indices[l]] - point

                    norm1 = np.linalg.norm(v1)
                    norm2 = np.linalg.norm(v2)

                    if norm1 > 1e-10 and norm2 > 1e-10:
                        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
                        # Clamp to [-1, 1] for numerical stability
                        cos_angle = np.clip(cos_angle, -1.0, 1.0)
                        angle = np.arccos(cos_angle)
                        angles.append(angle)

            if angles:
                # Points at the knee have smaller angles (sharper bend)
                # So we use negative mean angle as score
                angle_scores[i] = -np.mean(angles)

        # Also consider weighted distance from ideal point
        # The ideal is origin (best in all objectives)
        weights = np.ones(normalized_obj.shape[1]) / normalized_obj.shape[1]
        weighted_dist = np.sum(normalized_obj * weights, axis=1)

        # Normalize both scores to [0, 1]
        if np.std(angle_scores) > 1e-10:
            angle_scores_norm = (angle_scores - np.min(angle_scores)) / (
                np.max(angle_scores) - np.min(angle_scores)
            )
        else:
            angle_scores_norm = np.zeros(n_solutions)

        if np.std(weighted_dist) > 1e-10:
            dist_scores_norm = 1.0 - (weighted_dist - np.min(weighted_dist)) / (
                np.max(weighted_dist) - np.min(weighted_dist)
            )
        else:
            dist_scores_norm = np.ones(n_solutions)

        # Combined score: 70% angle-based, 30% distance-based
        combined_scores = 0.7 * angle_scores_norm + 0.3 * dist_scores_norm

        return int(np.argmax(combined_scores))

    def _rank_features_by_contribution(
        self,
        selected_features: List[str],
        all_features: List[str],
        fitness_fn,
        top_n: int,
        verbose: bool = False,
    ) -> List[str]:
        """
        Rank features by their contribution within the selected subset.

        Uses ablation (drop-one) analysis: contribution = full_fitness - fitness_without_feature.
        Higher contribution drop = more important feature.

        This approach correctly captures feature interactions and synergies,
        unlike individual feature evaluation which ignores correlations.

        Parameters
        ----------
        selected_features : List[str]
            Features selected by GA
        all_features : List[str]
            All candidate feature names
        fitness_fn : Callable
            Fitness function that takes a binary chromosome
        top_n : int
            Number of features to return
        verbose : bool
            Print progress

        Returns
        -------
        List[str]
            Top N features ranked by contribution
        """
        if len(selected_features) <= top_n:
            return selected_features

        if verbose:
            print(
                f"\n  Ranking {len(selected_features)} features by contribution (drop-one analysis)..."
            )

        # Build full chromosome for selected features
        full_chromosome = np.zeros(len(all_features), dtype=int)
        for feature in selected_features:
            idx = all_features.index(feature)
            full_chromosome[idx] = 1

        # Compute baseline fitness with all selected features
        baseline_fitness = fitness_fn(full_chromosome)

        if verbose:
            print(
                f"    Baseline fitness (all {len(selected_features)} features): {baseline_fitness:.6f}"
            )

        # Compute contribution of each feature by removing it
        contributions = {}
        for feature in selected_features:
            idx = all_features.index(feature)

            # Create chromosome without this feature
            reduced_chromosome = full_chromosome.copy()
            reduced_chromosome[idx] = 0

            # Ensure at least one feature remains
            if np.sum(reduced_chromosome) == 0:
                # This is the only feature - give it maximum contribution
                contributions[feature] = float("inf")
                continue

            # Compute fitness without this feature
            reduced_fitness = fitness_fn(reduced_chromosome)

            # Contribution = how much fitness drops when feature is removed
            # Higher drop = more important feature
            contribution = baseline_fitness - reduced_fitness
            contributions[feature] = contribution

        # Sort by contribution (descending - highest contribution first)
        sorted_features = sorted(contributions.items(), key=lambda x: x[1], reverse=True)

        if verbose:
            print(f"    Feature contributions (top 10):")
            for feat, contrib in sorted_features[:10]:
                print(f"      {feat}: {contrib:.6f}")

        # Return top N features
        top_features = [f for f, c in sorted_features[:top_n]]

        if verbose:
            print(f"    Selected top {top_n}: {top_features}")

        return top_features

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply feature selection to data.

        Preserves non-candidate columns (datetime, group, ID, string columns)
        that were not part of the feature selection process, in addition to
        the selected features and outcome.

        Parameters
        ----------
        data : pd.DataFrame
            Data to transform

        Returns
        -------
        transformed : pd.DataFrame
            Data with selected features, outcome, and non-candidate columns
        """
        if not self._is_prepared:
            raise RuntimeError("Step must be prepared before baking")

        keep_cols = []
        # Always keep outcome
        if self.outcome in data.columns:
            keep_cols.append(self.outcome)
        # Keep selected features
        keep_cols.extend(self._selected_features)
        # Preserve non-candidate columns (datetime, group, ID, string, etc.)
        non_candidate_cols = [
            c
            for c in data.columns
            if c not in self._feature_names and c != self.outcome and c not in keep_cols
        ]
        keep_cols.extend(non_candidate_cols)

        # Only keep columns that exist in the data
        keep_cols = [c for c in keep_cols if c in data.columns]
        return data[keep_cols].copy()

    def get_selected_features(self) -> List[str]:
        """
        Get list of selected features.

        Returns
        -------
        features : List[str]
            Selected feature names
        """
        if not self._is_prepared:
            raise RuntimeError("Step must be prepared before accessing selected features")
        return self._selected_features.copy()

    def get_fitness_history(self) -> List[float]:
        """
        Get GA fitness history (best fitness per generation).

        Returns
        -------
        history : List[float]
            Fitness values per generation
        """
        if not self._is_prepared:
            raise RuntimeError("Step must be prepared before accessing history")
        return self._ga_history.copy()

    def plot_convergence(self):
        """
        Plot GA convergence curve.

        Returns
        -------
        fig : matplotlib.figure.Figure
            Convergence plot
        """
        if not self._is_prepared:
            raise RuntimeError("Step must be prepared before plotting")

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib is required for plotting. Install with: pip install matplotlib"
            )

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(range(len(self._ga_history)), self._ga_history, linewidth=2)
        ax.set_xlabel("Generation", fontsize=12)
        ax.set_ylabel("Best Fitness", fontsize=12)
        ax.set_title(f"GA Convergence ({self.metric})", fontsize=14, fontweight="bold")
        ax.grid(True, alpha=0.3)

        # Add convergence annotation
        if self._converged:
            ax.axvline(self._n_generations, color="red", linestyle="--", alpha=0.5)
            ax.text(
                self._n_generations,
                ax.get_ylim()[1] * 0.95,
                f"Converged\n(gen {self._n_generations})",
                ha="center",
                fontsize=10,
                color="red",
            )

        plt.tight_layout()
        return fig

    def plot_pareto_front(
        self,
        show_knee: bool = True,
        show_selected: bool = True,
        objective_labels: Optional[List[str]] = None,
    ):
        """
        Plot Pareto front from NSGA-II optimization.

        Parameters
        ----------
        show_knee : bool, default=True
            Highlight the knee point solution
        show_selected : bool, default=True
            Highlight the selected solution
        objective_labels : List[str], optional
            Custom labels for objectives

        Returns
        -------
        fig : matplotlib.figure.Figure
            Pareto front scatter plot

        Raises
        ------
        RuntimeError
            If step not prepared or not using NSGA-II
        """
        if not self._is_prepared:
            raise RuntimeError("Step must be prepared before plotting")

        if self._pareto_front is None:
            raise RuntimeError("plot_pareto_front() only available when use_nsga2=True")

        try:
            import matplotlib.pyplot as plt
        except ImportError:
            raise ImportError(
                "matplotlib required for plotting. Install with: pip install matplotlib"
            )

        n_objectives = self._pareto_objectives.shape[1]

        # Set default labels
        if objective_labels is None:
            objective_labels = self.nsga2_objectives

        if n_objectives == 2:
            fig, ax = plt.subplots(figsize=(10, 8))

            # Plot all Pareto front solutions
            ax.scatter(
                self._pareto_objectives[:, 0],
                self._pareto_objectives[:, 1],
                c="steelblue",
                alpha=0.7,
                s=100,
                edgecolors="black",
                linewidths=0.5,
                label="Pareto Front",
            )

            # Highlight knee point if requested
            if show_knee:
                knee_idx = self._find_knee_point(self._pareto_objectives)
                ax.scatter(
                    self._pareto_objectives[knee_idx, 0],
                    self._pareto_objectives[knee_idx, 1],
                    c="red",
                    s=250,
                    marker="*",
                    edgecolors="darkred",
                    linewidths=1,
                    label="Knee Point",
                    zorder=5,
                )

            # Annotate with feature counts
            for i, (obj1, obj2) in enumerate(self._pareto_objectives):
                n_features = np.sum(self._pareto_front[i])
                ax.annotate(
                    f"{n_features}",
                    (obj1, obj2),
                    fontsize=8,
                    ha="center",
                    va="bottom",
                    xytext=(0, 5),
                    textcoords="offset points",
                )

            ax.set_xlabel(f"Objective 1: {objective_labels[0]}", fontsize=12)
            ax.set_ylabel(f"Objective 2: {objective_labels[1]}", fontsize=12)
            ax.set_title("NSGA-II Pareto Front", fontsize=14, fontweight="bold")
            ax.legend(loc="best")
            ax.grid(True, alpha=0.3)

        elif n_objectives == 3:
            # 3D scatter plot
            fig = plt.figure(figsize=(12, 9))
            ax = fig.add_subplot(111, projection="3d")

            ax.scatter(
                self._pareto_objectives[:, 0],
                self._pareto_objectives[:, 1],
                self._pareto_objectives[:, 2],
                c="steelblue",
                alpha=0.7,
                s=100,
                edgecolors="black",
                linewidths=0.5,
                label="Pareto Front",
            )

            if show_knee:
                knee_idx = self._find_knee_point(self._pareto_objectives)
                ax.scatter(
                    [self._pareto_objectives[knee_idx, 0]],
                    [self._pareto_objectives[knee_idx, 1]],
                    [self._pareto_objectives[knee_idx, 2]],
                    c="red",
                    s=250,
                    marker="*",
                    edgecolors="darkred",
                    linewidths=1,
                    label="Knee Point",
                    zorder=5,
                )

            ax.set_xlabel(f"{objective_labels[0]}", fontsize=10)
            ax.set_ylabel(f"{objective_labels[1]}", fontsize=10)
            ax.set_zlabel(f"{objective_labels[2]}", fontsize=10)
            ax.set_title("NSGA-II Pareto Front (3D)", fontsize=14, fontweight="bold")
            ax.legend(loc="best")

        else:
            # For 4+ objectives, use parallel coordinates
            fig, ax = plt.subplots(figsize=(12, 6))

            for i, objectives in enumerate(self._pareto_objectives):
                alpha = 0.5
                color = "steelblue"
                ax.plot(range(n_objectives), objectives, alpha=alpha, color=color, linewidth=1)

            if show_knee:
                knee_idx = self._find_knee_point(self._pareto_objectives)
                ax.plot(
                    range(n_objectives),
                    self._pareto_objectives[knee_idx],
                    color="red",
                    linewidth=3,
                    label="Knee Point",
                )

            ax.set_xticks(range(n_objectives))
            ax.set_xticklabels(objective_labels, fontsize=10)
            ax.set_ylabel("Objective Value", fontsize=12)
            ax.set_title(
                "NSGA-II Pareto Front (Parallel Coordinates)", fontsize=14, fontweight="bold"
            )
            if show_knee:
                ax.legend(loc="best")
            ax.grid(True, alpha=0.3)

        plt.tight_layout()
        return fig


def step_select_genetic_algorithm(
    recipe,
    outcome: str,
    model,
    columns=None,
    metric: Union[str, Callable] = "rmse",
    maximize: bool = False,
    top_n: Optional[int] = None,
    min_features: int = 1,
    max_features: Optional[int] = None,
    constraints: Dict[str, Dict[str, Any]] = None,
    mandatory_features: List[str] = None,
    forbidden_features: List[str] = None,
    feature_costs: Dict[str, float] = None,
    max_total_cost: Optional[float] = None,
    cost_weight: float = 0.0,
    sparsity_weight: float = 0.0,
    warm_start: Union[None, str, np.ndarray] = None,
    population_size: int = 50,
    generations: int = 100,
    mutation_rate: float = 0.1,
    crossover_rate: float = 0.8,
    elitism: float = 0.1,
    tournament_size: int = 3,
    crossover_method: str = "single_point",
    selection_method: str = "tournament",
    initial_selection_rate: float = 0.5,
    cv_folds: int = 5,
    cv_type: str = "timeseries",
    cv_gap: int = 0,
    convergence_threshold: float = 1e-4,
    convergence_patience: int = 10,
    adaptive_mutation: bool = False,
    adaptive_crossover: bool = False,
    relax_constraints_after: Optional[int] = None,
    relaxation_rate: float = 0.05,
    n_jobs: int = 1,
    cache_fitness: bool = True,
    n_ensemble: int = 1,
    ensemble_strategy: str = "voting",
    ensemble_threshold: float = 0.5,
    maintain_diversity: bool = False,
    diversity_threshold: float = 0.3,
    fitness_sharing_sigma: float = 0.5,
    use_nsga2: bool = False,
    nsga2_objectives: List[str] = None,
    nsga2_selection_method: str = "knee_point",
    nsga2_selection_index: int = 0,
    nan_handling: str = "error",
    random_state: Optional[int] = None,
    verbose: bool = False,
    skip: bool = False,
    id: Optional[str] = None,
):
    """
    Add genetic algorithm feature selection step to recipe.

    This convenience function adds a StepSelectGeneticAlgorithm to a recipe.
    See StepSelectGeneticAlgorithm for full documentation.

    Parameters
    ----------
    recipe : Recipe
        Recipe object to add step to
    outcome : str
        Name of outcome variable
    model : ModelSpec
        Parsnip model specification for fitness evaluation
    columns : selector, optional
        Columns to consider for selection. If None, uses all numeric predictors.
    metric : str or Callable, default='rmse'
        Metric to optimize. Built-in: 'rmse', 'mae', 'mape', 'smape', 'r_squared',
        'adjusted_r_squared', 'accuracy', 'f1', 'precision', 'recall', 'auc_roc',
        'log_loss', 'brier_score'. Can also be callable f(y_true, y_pred) -> float.
    maximize : bool, default=False
        Whether to maximize metric (True for R², accuracy) or minimize (False for RMSE, MAE)
    top_n : int, optional
        Exact number of features to select using contribution-based ranking
    min_features : int, default=1
        Minimum number of features that must be selected
    max_features : int, optional
        Maximum number of features allowed
    constraints : dict, optional
        Statistical constraints (p_value, coef_stability, vif, effect_size, outcome_correlation)
    mandatory_features : list, optional
        Features that must always be included
    forbidden_features : list, optional
        Features that must never be included
    feature_costs : dict, optional
        Cost associated with each feature (for cost_weight or NSGA-II 'cost' objective)
    max_total_cost : float, optional
        Maximum total cost of selected features
    cost_weight : float, default=0.0
        Weight for cost penalty in fitness function
    sparsity_weight : float, default=0.0
        Weight for sparsity penalty in fitness function
    warm_start : None, str, or ndarray, default=None
        Population seeding: None, 'importance', 'low_correlation', or custom array
    population_size : int, default=50
        GA population size (must be even for NSGA-II)
    generations : int, default=100
        Maximum number of GA generations
    mutation_rate : float, default=0.1
        Probability of bit-flip mutation per gene
    crossover_rate : float, default=0.8
        Probability of crossover between parent pairs
    elitism : float, default=0.1
        Proportion of top individuals to preserve
    tournament_size : int, default=3
        Tournament selection size
    crossover_method : str, default='single_point'
        Crossover operator: 'single_point', 'two_point', 'uniform'
    selection_method : str, default='tournament'
        Parent selection: 'tournament', 'roulette', 'rank'
    initial_selection_rate : float, default=0.5
        Initial probability of feature selection in random chromosomes
    cv_folds : int, default=5
        Number of cross-validation folds for fitness evaluation
    cv_type : str, default='timeseries'
        Type of CV: 'timeseries' (default), 'blocked', or 'kfold'
    cv_gap : int, default=0
        Gap between train/test for 'blocked' cv_type
    convergence_threshold : float, default=1e-4
        Minimum fitness improvement to continue evolution
    convergence_patience : int, default=10
        Generations without improvement before early stopping
    adaptive_mutation : bool, default=False
        Dynamically adjust mutation rate based on diversity
    adaptive_crossover : bool, default=False
        Dynamically adjust crossover rate based on diversity
    relax_constraints_after : int, optional
        Generation to start relaxing constraints
    relaxation_rate : float, default=0.05
        Rate of constraint relaxation per generation
    n_jobs : int, default=1
        Number of parallel jobs for fitness evaluation (-1 = all cores)
    cache_fitness : bool, default=True
        Cache fitness for duplicate chromosomes
    n_ensemble : int, default=1
        Number of GA runs for ensemble mode (incompatible with NSGA-II)
    ensemble_strategy : str, default='voting'
        Ensemble aggregation: 'voting', 'frequency', 'union', 'intersection'
    ensemble_threshold : float, default=0.5
        Threshold for voting/frequency strategies
    maintain_diversity : bool, default=False
        Use fitness sharing to maintain diversity
    diversity_threshold : float, default=0.3
        Minimum diversity threshold
    fitness_sharing_sigma : float, default=0.5
        Sharing radius for fitness sharing
    use_nsga2 : bool, default=False
        Use NSGA-II multi-objective optimization
    nsga2_objectives : list, optional
        NSGA-II objectives: 'performance', 'sparsity', 'cost'
    nsga2_selection_method : str, default='knee_point'
        Pareto front selection: 'knee_point', 'min_features', 'best_performance', 'index'
    nsga2_selection_index : int, default=0
        Index for 'index' selection method
    nan_handling : str, default='error'
        NaN handling: 'error', 'drop', 'impute'
    random_state : int, optional
        Random seed for reproducibility (uses isolated RandomState)
    verbose : bool, default=False
        Print progress during optimization
    skip : bool, default=False
        Skip this step
    id : str, optional
        Unique step identifier

    Returns
    -------
    recipe : Recipe
        Recipe with added step

    Examples
    --------
    >>> from py_recipes import recipe
    >>> from py_recipes.steps import step_select_genetic_algorithm
    >>> from py_parsnip import linear_reg
    >>>
    >>> # Basic usage
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     metric='rmse',
    ...     top_n=10,
    ...     generations=50
    ... )
    >>>
    >>> # Multi-objective with NSGA-II
    >>> rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
    ...     outcome='y',
    ...     model=linear_reg(),
    ...     use_nsga2=True,
    ...     nsga2_objectives=['performance', 'sparsity'],
    ...     nsga2_selection_method='knee_point'
    ... )

    See Also
    --------
    StepSelectGeneticAlgorithm : Class with full parameter documentation
    """
    if constraints is None:
        constraints = {}
    if mandatory_features is None:
        mandatory_features = []
    if forbidden_features is None:
        forbidden_features = []
    if feature_costs is None:
        feature_costs = {}
    if nsga2_objectives is None:
        nsga2_objectives = ["performance", "sparsity"]

    step = StepSelectGeneticAlgorithm(
        outcome=outcome,
        model=model,
        columns=columns,
        metric=metric,
        maximize=maximize,
        top_n=top_n,
        min_features=min_features,
        max_features=max_features,
        constraints=constraints,
        mandatory_features=mandatory_features,
        forbidden_features=forbidden_features,
        feature_costs=feature_costs,
        max_total_cost=max_total_cost,
        cost_weight=cost_weight,
        sparsity_weight=sparsity_weight,
        warm_start=warm_start,
        population_size=population_size,
        generations=generations,
        mutation_rate=mutation_rate,
        crossover_rate=crossover_rate,
        elitism=elitism,
        tournament_size=tournament_size,
        crossover_method=crossover_method,
        selection_method=selection_method,
        initial_selection_rate=initial_selection_rate,
        cv_folds=cv_folds,
        cv_type=cv_type,
        cv_gap=cv_gap,
        convergence_threshold=convergence_threshold,
        convergence_patience=convergence_patience,
        adaptive_mutation=adaptive_mutation,
        adaptive_crossover=adaptive_crossover,
        relax_constraints_after=relax_constraints_after,
        relaxation_rate=relaxation_rate,
        n_jobs=n_jobs,
        cache_fitness=cache_fitness,
        n_ensemble=n_ensemble,
        ensemble_strategy=ensemble_strategy,
        ensemble_threshold=ensemble_threshold,
        maintain_diversity=maintain_diversity,
        diversity_threshold=diversity_threshold,
        fitness_sharing_sigma=fitness_sharing_sigma,
        use_nsga2=use_nsga2,
        nsga2_objectives=nsga2_objectives,
        nsga2_selection_method=nsga2_selection_method,
        nsga2_selection_index=nsga2_selection_index,
        nan_handling=nan_handling,
        random_state=random_state,
        verbose=verbose,
        skip=skip,
        id=id,
    )
    recipe.steps.append(step)
    return recipe
