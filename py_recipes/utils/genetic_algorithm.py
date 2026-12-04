"""
Genetic Algorithm implementation for feature selection.

This module provides a flexible genetic algorithm framework for optimizing
binary feature selection problems with support for constraints and convergence detection.
"""

import logging
import numpy as np
from collections import OrderedDict
from typing import Callable, Optional, List, Tuple, Any, Dict
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class GAConfig:
    """
    Configuration for genetic algorithm parameters.

    Parameters
    ----------
    population_size : int, default=50
        Number of individuals in the population
    generations : int, default=100
        Maximum number of generations to evolve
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
        Parent selection method: 'tournament', 'roulette', 'rank', or 'sus'
        - 'tournament': Tournament selection (default, most common)
        - 'roulette': Fitness-proportionate selection (biased toward high fitness)
        - 'rank': Rank-based selection (less sensitive to fitness scale)
        - 'sus': Stochastic Universal Sampling (theoretically superior to roulette)
    initial_selection_rate : float, default=0.5
        Initial probability of feature selection when generating random chromosomes
    min_features : int, default=1
        Minimum number of features that must be selected
    convergence_threshold : float, default=1e-4
        Minimum fitness improvement to continue evolution
    convergence_patience : int, default=10
        Generations without improvement before early stopping
    adaptive_mutation : bool, default=False
        Dynamically adjust mutation rate based on population diversity
    adaptive_crossover : bool, default=False
        Dynamically adjust crossover rate based on population diversity
    n_jobs : int, default=1
        Number of parallel jobs for fitness evaluation (-1 = all cores)
    cache_fitness : bool, default=True
        Cache fitness evaluations for duplicate chromosomes
    maintain_diversity : bool, default=False
        Use fitness sharing to maintain population diversity
    diversity_threshold : float, default=0.3
        Minimum diversity threshold when maintain_diversity=True
    fitness_sharing_sigma : float, default=0.5
        Sharing radius for fitness sharing (niche radius)
    random_state : int, optional
        Random seed for reproducibility (uses isolated Generator)
    verbose : bool, default=False
        Print progress during evolution
    max_cache_size : int, optional
        Maximum number of entries in the fitness cache. Defaults to 10 * population_size.
        Only used when cache_fitness=True.
    """

    population_size: int = 50
    generations: int = 100
    mutation_rate: float = 0.1
    crossover_rate: float = 0.8
    elitism: float = 0.1
    tournament_size: int = 3
    crossover_method: str = "single_point"  # 'single_point', 'two_point', 'uniform'
    selection_method: str = "tournament"  # 'tournament', 'roulette', 'rank'
    initial_selection_rate: float = 0.5  # Initial probability of feature selection
    min_features: int = 1  # Minimum features to select
    max_features: Optional[int] = None  # Maximum features to select (None = no limit)
    convergence_threshold: float = 1e-4
    convergence_patience: int = 10
    adaptive_mutation: bool = False
    adaptive_crossover: bool = False
    n_jobs: int = 1
    cache_fitness: bool = True  # Cache fitness evaluations for duplicate chromosomes
    maintain_diversity: bool = False
    diversity_threshold: float = 0.3
    fitness_sharing_sigma: float = 0.5
    random_state: Optional[int] = None
    verbose: bool = False
    max_cache_size: Optional[int] = None

    def __post_init__(self):
        """Validate configuration parameters."""
        if self.population_size < 2:
            raise ValueError("population_size must be >= 2")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not (0 <= self.mutation_rate <= 1):
            raise ValueError("mutation_rate must be in [0, 1]")
        if not (0 <= self.crossover_rate <= 1):
            raise ValueError("crossover_rate must be in [0, 1]")
        if not (0 <= self.elitism <= 1):
            raise ValueError("elitism must be in [0, 1]")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be >= 2")
        valid_crossover_methods = ["single_point", "two_point", "uniform"]
        if self.crossover_method not in valid_crossover_methods:
            raise ValueError(f"crossover_method must be one of {valid_crossover_methods}")
        valid_selection_methods = ["tournament", "roulette", "rank", "sus"]
        if self.selection_method not in valid_selection_methods:
            raise ValueError(f"selection_method must be one of {valid_selection_methods}")
        if not (0 < self.initial_selection_rate <= 1):
            raise ValueError("initial_selection_rate must be in (0, 1]")
        if self.min_features < 1:
            raise ValueError("min_features must be >= 1")
        if self.max_features is not None:
            if self.max_features < 1:
                raise ValueError("max_features must be >= 1")
            if self.max_features < self.min_features:
                raise ValueError("max_features must be >= min_features")
        if self.convergence_threshold < 0:
            raise ValueError("convergence_threshold must be >= 0")
        if self.convergence_patience < 1:
            raise ValueError("convergence_patience must be >= 1")
        if self.n_jobs < -1 or self.n_jobs == 0:
            raise ValueError("n_jobs must be -1 (all cores), or >= 1")
        if not (0 <= self.diversity_threshold <= 1):
            raise ValueError("diversity_threshold must be in [0, 1]")
        if self.fitness_sharing_sigma <= 0:
            raise ValueError("fitness_sharing_sigma must be > 0")
        # Default max_cache_size to 10 * population_size
        if self.max_cache_size is None:
            self.max_cache_size = 10 * self.population_size


class GeneticAlgorithm:
    """
    Genetic Algorithm for binary feature selection optimization.

    This class implements a flexible genetic algorithm with:
    - Binary chromosome encoding (0/1 for feature excluded/included)
    - Multiple selection methods (tournament, roulette, rank)
    - Multiple crossover methods (single-point, two-point, uniform)
    - Bit-flip mutation with optional adaptive rates
    - Elitism for preserving best solutions
    - Convergence detection with patience
    - Fitness caching for performance optimization
    - Diversity maintenance via fitness sharing
    - Support for feature constraints (mandatory, forbidden, cost limits)

    Note: Parallel fitness evaluation within a single GA instance is not thread-safe.
    Use Island GA for parallel execution.

    Parameters
    ----------
    n_features : int
        Number of features (chromosome length)
    fitness_function : Callable[[np.ndarray], float]
        Function that evaluates a chromosome and returns fitness score (higher is better)
    config : GAConfig, optional
        Configuration parameters for the GA
    mandatory_indices : list, optional
        Indices of features that must always be selected
    forbidden_indices : list, optional
        Indices of features that must never be selected
    feature_costs : ndarray, optional
        Cost array for each feature (for cost constraints)
    max_cost : float, optional
        Maximum total cost allowed for selected features
    seed_chromosomes : ndarray, optional
        Initial chromosomes for warm start
    generation_callback : callable, optional
        Function called after each generation with generation number

    Attributes
    ----------
    population_ : np.ndarray
        Current population of chromosomes (shape: population_size × n_features)
    fitness_scores_ : np.ndarray
        Fitness scores for current population
    best_chromosome_ : np.ndarray
        Best chromosome found so far
    best_fitness_ : float
        Fitness of best chromosome
    fitness_history_ : List[float]
        Best fitness per generation
    diversity_history_ : List[float]
        Population diversity per generation
    converged_ : bool
        Whether the algorithm converged before max generations
    n_generations_ : int
        Number of generations executed

    Examples
    --------
    >>> def fitness_fn(chromosome):
    ...     # Simple fitness: number of selected features
    ...     return np.sum(chromosome)
    >>>
    >>> ga = GeneticAlgorithm(n_features=10, fitness_function=fitness_fn)
    >>> best_chromosome, best_fitness, history = ga.evolve()
    >>> print(f"Selected features: {np.where(best_chromosome)[0]}")
    >>>
    >>> # With custom configuration
    >>> config = GAConfig(
    ...     population_size=100,
    ...     generations=200,
    ...     crossover_method='uniform',
    ...     selection_method='rank',
    ...     cache_fitness=True
    ... )
    >>> ga = GeneticAlgorithm(n_features=20, fitness_function=fitness_fn, config=config)
    >>> best, fitness, history = ga.evolve()
    >>>
    >>> # Get cache statistics
    >>> stats = ga.get_cache_stats()
    >>> print(f"Cache hit rate: {stats['hit_rate']:.2%}")
    """

    def __init__(
        self,
        n_features: int,
        fitness_function: Callable[[np.ndarray], float],
        config: Optional[GAConfig] = None,
        mandatory_indices: Optional[List[int]] = None,
        forbidden_indices: Optional[List[int]] = None,
        feature_costs: Optional[np.ndarray] = None,
        max_cost: Optional[float] = None,
        seed_chromosomes: Optional[np.ndarray] = None,
        generation_callback: Optional[Callable[[int], None]] = None,
    ):
        if n_features < 1:
            raise ValueError("n_features must be >= 1")

        self.n_features = n_features
        self.fitness_function = fitness_function
        self.config = config if config is not None else GAConfig()

        # Feature constraints
        self.mandatory_indices = mandatory_indices if mandatory_indices is not None else []
        self.forbidden_indices = forbidden_indices if forbidden_indices is not None else []
        self.feature_costs = feature_costs
        self.max_cost = max_cost

        # Warm start chromosomes
        self.seed_chromosomes = seed_chromosomes
        if self.seed_chromosomes is not None:
            # Validate seed chromosomes
            if len(self.seed_chromosomes.shape) != 2:
                raise ValueError("seed_chromosomes must be 2D array (n_seeds × n_features)")
            if self.seed_chromosomes.shape[1] != n_features:
                raise ValueError(f"seed_chromosomes must have {n_features} features")
            if not np.all(np.isin(self.seed_chromosomes, [0, 1])):
                raise ValueError("seed_chromosomes must be binary (0/1 values)")

        # Validate constraints
        if set(self.mandatory_indices) & set(self.forbidden_indices):
            raise ValueError("Feature cannot be both mandatory and forbidden")

        # Generation callback for relaxation
        self.generation_callback = generation_callback

        # Use isolated Generator instead of global seed
        # This prevents affecting other random operations in the program
        self._rng = np.random.default_rng(self.config.random_state)

        # State attributes (set during evolution)
        self.population_: Optional[np.ndarray] = None
        self.fitness_scores_: Optional[np.ndarray] = None
        self.best_chromosome_: Optional[np.ndarray] = None
        self.best_fitness_: float = -np.inf
        self.fitness_history_: List[float] = []
        self.converged_: bool = False
        self.n_generations_: int = 0

        # Adaptive rate tracking
        self.initial_mutation_rate_: float = self.config.mutation_rate
        self.initial_crossover_rate_: float = self.config.crossover_rate
        self.current_mutation_rate_: float = self.config.mutation_rate
        self.current_crossover_rate_: float = self.config.crossover_rate
        self.mutation_rate_history_: List[float] = []
        self.crossover_rate_history_: List[float] = []

        # 1/5 success rule tracking for adaptive mutation (Rechenberg)
        self._mutation_successes: int = 0
        self._mutation_attempts: int = 0
        self._success_rate_window: int = 50  # Track last N mutations
        self._recent_successes: List[bool] = []

        # Diversity tracking
        self.diversity_history_: List[float] = []
        self.shared_fitness_scores_: Optional[np.ndarray] = None

        # Fitness caching for duplicate chromosomes (OrderedDict for LRU eviction)
        self._fitness_cache: OrderedDict = OrderedDict() if self.config.cache_fitness else None
        self._cache_hits: int = 0
        self._cache_misses: int = 0
        # Cache context for invalidation (set externally via set_cache_context)
        self._cache_context: bytes = b""

        # RL hooks (used by StepSelectGeneticRL; default no-op)
        # _mutation_policy: optional RLMutationPolicy used by mutate() to
        #   choose flips when set. When None, mutate() takes the original
        #   uniform bit-flip path (byte-identical to pre-RL behaviour).
        # _mutation_callbacks: list of callables invoked after each
        #   policy-driven mutation with kwargs (parent, action, context).
        #   Used by the replay buffer to record (state, action) pairs;
        #   reward attribution happens in the GA evolve loop after fitness
        #   evaluation completes.
        # _per_feature_penalties / _feature_importance: per-call extras the
        #   policy may consume; populated by ConstraintEvaluator (CP3) and
        #   FeatureImportanceCache (CP4).
        self._mutation_policy = None
        self._mutation_callbacks: Optional[List[Callable]] = None
        self._per_feature_penalties: Optional[np.ndarray] = None
        self._feature_importance: Optional[np.ndarray] = None

    # --- RL integration -------------------------------------------------

    def set_mutation_policy(
        self,
        policy,
        callbacks: Optional[List[Callable]] = None,
    ) -> None:
        """
        Plug an :class:`RLMutationPolicy` into ``mutate()``.

        Parameters
        ----------
        policy : RLMutationPolicy or None
            Policy whose ``predict_mutation(chrom, context, rng)`` will
            replace uniform bit-flip mutation. Pass ``None`` to restore
            vanilla GA behaviour.
        callbacks : list of callable, optional
            Each callback is called with kwargs
            ``(parent, action, context)`` after every policy-driven
            mutation. Reward / next_state recording happens later in the
            evolve loop (see :meth:`evolve`).
        """
        self._mutation_policy = policy
        self._mutation_callbacks = list(callbacks) if callbacks else None

    def set_per_feature_penalties(self, penalties: Optional[np.ndarray]) -> None:
        """Set the per-feature constraint penalty vector (CP3 hook)."""
        self._per_feature_penalties = (
            np.asarray(penalties, dtype=np.float32) if penalties is not None else None
        )

    def set_feature_importance(self, importance: Optional[np.ndarray]) -> None:
        """Set the cached feature-importance vector (CP4 hook)."""
        self._feature_importance = (
            np.asarray(importance, dtype=np.float32) if importance is not None else None
        )

    def _build_mutation_context(self) -> dict:
        """Snapshot the GA's current state for RL policy consumption."""
        gens = self.config.generations or 1
        progress = float(self.n_generations_) / float(max(gens, 1))
        diversity = float(self.diversity_history_[-1]) if self.diversity_history_ else 0.5
        ctx = {
            "n_features": self.n_features,
            "mandatory_indices": list(self.mandatory_indices),
            "forbidden_indices": list(self.forbidden_indices),
            "max_features": self.config.max_features,
            "mutation_rate": float(self.current_mutation_rate_),
            "generation": int(self.n_generations_),
            "generation_progress": min(max(progress, 0.0), 1.0),
            "diversity_index": min(max(diversity, 0.0), 1.0),
        }
        if self._per_feature_penalties is not None:
            ctx["per_feature_penalties"] = self._per_feature_penalties.copy()
        if self._feature_importance is not None:
            ctx["feature_importance"] = self._feature_importance.copy()
        return ctx

    def _enforce_chromosome_constraints(self, chromosome: np.ndarray) -> np.ndarray:
        """
        Re-apply the GA's hard constraints to a candidate chromosome.

        Used as a safety net after the RL policy returns an action: even
        if the policy already respects mandatory/forbidden/max_features,
        we re-enforce them so an external policy can never violate the
        GA's invariants.

        NOTE: this duplicates the constraint logic at the tail of
        :meth:`mutate` (lines ~895-915 in the no-policy path). The
        duplication is intentional — the RL safety net must be a hard
        gate regardless of what the original mutation path does — but
        any future change to the no-policy constraint logic must be
        mirrored here.
        """
        out = chromosome.astype(np.uint8, copy=True)
        if self.mandatory_indices:
            out[self.mandatory_indices] = 1
        if self.forbidden_indices:
            out[self.forbidden_indices] = 0

        # Ensure at least one non-forbidden feature is selected.
        selectable = [j for j in range(self.n_features) if j not in self.forbidden_indices]
        if selectable and np.sum(out[selectable]) == 0:
            out[self._rng.choice(selectable)] = 1

        # Enforce max_features by removing excess non-mandatory selections.
        if self.config.max_features is not None:
            n_selected = int(np.sum(out))
            if n_selected > self.config.max_features:
                selected = np.where(out == 1)[0]
                removable = [i for i in selected if i not in self.mandatory_indices]
                n_remove = n_selected - self.config.max_features
                if n_remove > 0 and len(removable) >= n_remove:
                    drop = self._rng.choice(removable, size=n_remove, replace=False)
                    out[drop] = 0
        return out

    def _mutate_with_policy(self, chromosome: np.ndarray) -> np.ndarray:
        """
        RL-policy-driven mutation path.

        Only invoked when ``self._mutation_policy`` is set; the no-policy
        fallback lives inline in :meth:`mutate`.
        """
        context = self._build_mutation_context()
        action = self._mutation_policy.predict_mutation(chromosome, context, self._rng)
        action = self._enforce_chromosome_constraints(action)
        if self._mutation_callbacks:
            for cb in self._mutation_callbacks:
                cb(parent=chromosome.copy(), action=action.copy(), context=context)
        return action

    def initialize_population(self) -> np.ndarray:
        """
        Initialize binary population with optional warm start.

        Each chromosome has 50% probability of each bit being 1.
        If seed_chromosomes are provided, they replace initial individuals.
        Ensures at least one feature is selected per chromosome.
        Respects mandatory and forbidden feature constraints.

        Returns
        -------
        population : np.ndarray
            Binary population matrix (population_size × n_features), dtype=uint8
            for memory efficiency (8x smaller than int64)
        """
        # Start with random population using uint8 for memory efficiency
        # uint8 is sufficient for binary 0/1 values and uses 8x less memory
        population = self._rng.integers(
            0, 2, size=(self.config.population_size, self.n_features)
        ).astype(np.uint8)

        # Incorporate seed chromosomes if provided (warm start)
        if self.seed_chromosomes is not None:
            n_seeds = min(len(self.seed_chromosomes), self.config.population_size)
            # Replace first n_seeds individuals with seeds
            population[:n_seeds] = self.seed_chromosomes[:n_seeds].copy()

        # Apply mandatory and forbidden constraints to ALL individuals
        for i in range(self.config.population_size):
            # Set mandatory features to 1
            if self.mandatory_indices:
                population[i, self.mandatory_indices] = 1

            # Set forbidden features to 0
            if self.forbidden_indices:
                population[i, self.forbidden_indices] = 0

            # Ensure at least one non-forbidden feature is selected
            selectable_indices = [
                j for j in range(self.n_features) if j not in self.forbidden_indices
            ]
            if np.sum(population[i, selectable_indices]) == 0 and selectable_indices:
                # Select random selectable feature
                population[i, self._rng.choice(selectable_indices)] = 1

            # Enforce max_features constraint
            if self.config.max_features is not None:
                n_selected = np.sum(population[i])
                if n_selected > self.config.max_features:
                    # Get indices of currently selected features (excluding mandatory)
                    selected_indices = np.where(population[i] == 1)[0]
                    removable_indices = [
                        idx for idx in selected_indices if idx not in self.mandatory_indices
                    ]
                    # Randomly remove excess features
                    n_to_remove = int(n_selected - self.config.max_features)
                    if n_to_remove > 0 and len(removable_indices) >= n_to_remove:
                        remove_indices = self._rng.choice(
                            removable_indices, size=n_to_remove, replace=False
                        )
                        population[i, remove_indices] = 0

        return population

    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate fitness for all chromosomes in population.

        Uses caching to avoid re-evaluating duplicate chromosomes.
        Uses parallel evaluation if n_jobs > 1.

        Parameters
        ----------
        population : np.ndarray
            Population matrix (population_size × n_features)

        Returns
        -------
        fitness_scores : np.ndarray
            Fitness scores (population_size,)
        """
        # If caching is enabled, check cache first
        if self._fitness_cache is not None:
            fitness_scores = np.zeros(len(population))
            indices_to_evaluate = []
            chromosomes_to_evaluate = []

            for i, chromosome in enumerate(population):
                key = (chromosome.tobytes(), self._cache_context)
                if key in self._fitness_cache:
                    fitness_scores[i] = self._fitness_cache[key]
                    self._cache_hits += 1
                else:
                    indices_to_evaluate.append(i)
                    chromosomes_to_evaluate.append(chromosome)
                    self._cache_misses += 1

            # Evaluate non-cached chromosomes
            if chromosomes_to_evaluate:
                if self.config.n_jobs == 1:
                    new_scores = [
                        self.fitness_function(chromosome) for chromosome in chromosomes_to_evaluate
                    ]
                else:
                    from joblib import Parallel, delayed, cpu_count

                    from py_core.worker_threads import capped_worker_task

                    n_workers = cpu_count() if self.config.n_jobs == -1 else self.config.n_jobs
                    n_workers = min(n_workers, len(chromosomes_to_evaluate))
                    fitness = capped_worker_task(self.fitness_function, n_workers)
                    new_scores = Parallel(n_jobs=n_workers, backend="loky")(
                        delayed(fitness)(chromosome) for chromosome in chromosomes_to_evaluate
                    )

                # Store results in cache and fitness_scores
                for i, score in zip(indices_to_evaluate, new_scores):
                    fitness_scores[i] = score
                    key = (population[i].tobytes(), self._cache_context)
                    self._fitness_cache[key] = score

                # Evict oldest entries if cache exceeds max size
                while len(self._fitness_cache) > self.config.max_cache_size:
                    self._fitness_cache.popitem(last=False)

            return fitness_scores

        # No caching - evaluate all
        if self.config.n_jobs == 1:
            # Sequential evaluation
            fitness_scores = np.array(
                [self.fitness_function(chromosome) for chromosome in population]
            )
        else:
            # Parallel evaluation using joblib (handles closures better than multiprocessing)
            from joblib import Parallel, delayed, cpu_count

            from py_core.worker_threads import capped_worker_task

            # Determine number of workers
            n_workers = cpu_count() if self.config.n_jobs == -1 else self.config.n_jobs
            n_workers = min(n_workers, len(population))  # Don't use more workers than chromosomes

            # Evaluate in parallel, with per-worker thread caps
            fitness = capped_worker_task(self.fitness_function, n_workers)
            fitness_scores = np.array(
                Parallel(n_jobs=n_workers, backend="loky")(
                    delayed(fitness)(chromosome) for chromosome in population
                )
            )

        return fitness_scores

    def set_cache_context(
        self, metric_name: str = "", data_shape: Tuple = (), cv_folds: int = 0
    ) -> None:
        """
        Set context for cache key invalidation.

        When the evaluation context changes (different metric, data, or CV folds),
        cached fitness values from the old context are no longer valid. This method
        updates the context hash included in all cache keys.

        Parameters
        ----------
        metric_name : str
            Name of the metric being optimized
        data_shape : tuple
            Shape of the training data
        cv_folds : int
            Number of CV folds used in evaluation
        """
        import hashlib

        context_str = f"{metric_name}|{data_shape}|{cv_folds}"
        self._cache_context = hashlib.md5(context_str.encode()).digest()
        # Clear existing cache since context changed
        if self._fitness_cache is not None:
            self._fitness_cache.clear()

    def get_cache_stats(self) -> Dict[str, int]:
        """
        Get fitness cache statistics.

        Returns
        -------
        stats : Dict[str, int]
            Dictionary with 'hits', 'misses', 'size' keys
        """
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "size": len(self._fitness_cache) if self._fitness_cache is not None else 0,
        }

    def tournament_selection(
        self, population: np.ndarray, fitness_scores: np.ndarray
    ) -> np.ndarray:
        """
        Select one parent using tournament selection.

        Randomly selects tournament_size individuals and returns the best one.

        Parameters
        ----------
        population : np.ndarray
            Population matrix
        fitness_scores : np.ndarray
            Fitness scores

        Returns
        -------
        parent : np.ndarray
            Selected parent chromosome
        """
        # Select random tournament participants
        tournament_indices = self._rng.choice(
            len(population), size=self.config.tournament_size, replace=False
        )

        # Get fitness of tournament participants
        tournament_fitness = fitness_scores[tournament_indices]

        # Return best individual from tournament
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx].copy()

    def select_parent(self, population: np.ndarray, fitness_scores: np.ndarray) -> np.ndarray:
        """
        Select a parent using the configured selection method.

        Parameters
        ----------
        population : np.ndarray
            Population matrix
        fitness_scores : np.ndarray
            Fitness scores

        Returns
        -------
        parent : np.ndarray
            Selected parent chromosome
        """
        if self.config.selection_method == "tournament":
            return self.tournament_selection(population, fitness_scores)
        elif self.config.selection_method == "roulette":
            return self._roulette_selection(population, fitness_scores)
        elif self.config.selection_method == "rank":
            return self._rank_selection(population, fitness_scores)
        elif self.config.selection_method == "sus":
            return self._sus_selection(population, fitness_scores)
        else:
            return self.tournament_selection(population, fitness_scores)

    def _roulette_selection(self, population: np.ndarray, fitness_scores: np.ndarray) -> np.ndarray:
        """
        Fitness-proportionate (roulette wheel) selection.

        Parameters
        ----------
        population : np.ndarray
            Population matrix
        fitness_scores : np.ndarray
            Fitness scores

        Returns
        -------
        parent : np.ndarray
            Selected parent chromosome
        """
        # Shift fitness to positive values
        min_fitness = np.min(fitness_scores)
        shifted = fitness_scores - min_fitness + 1e-10

        # Calculate selection probabilities
        total = np.sum(shifted)
        if total <= 0:
            # Uniform selection if all fitness values are equal
            idx = self._rng.integers(0, len(population))
        else:
            probs = shifted / total
            idx = self._rng.choice(len(population), p=probs)

        return population[idx].copy()

    def _rank_selection(self, population: np.ndarray, fitness_scores: np.ndarray) -> np.ndarray:
        """
        Rank-based selection.

        Selection probability is proportional to rank, not fitness.
        Less sensitive to fitness scale than roulette selection.

        Parameters
        ----------
        population : np.ndarray
            Population matrix
        fitness_scores : np.ndarray
            Fitness scores

        Returns
        -------
        parent : np.ndarray
            Selected parent chromosome
        """
        # Assign ranks (1 = worst, N = best)
        ranks = np.argsort(np.argsort(fitness_scores)) + 1

        # Calculate selection probabilities from ranks
        total = np.sum(ranks)
        probs = ranks / total

        idx = self._rng.choice(len(population), p=probs)
        return population[idx].copy()

    def _sus_selection(self, population: np.ndarray, fitness_scores: np.ndarray) -> np.ndarray:
        """
        Stochastic Universal Sampling (SUS) - single parent selection.

        Falls back to drawing from pre-computed batch SUS indices when available,
        otherwise selects using a single pointer (equivalent to roulette).

        Parameters
        ----------
        population : np.ndarray
            Population matrix
        fitness_scores : np.ndarray
            Fitness scores

        Returns
        -------
        parent : np.ndarray
            Selected parent chromosome
        """
        # Use batch selection queue if available
        if hasattr(self, "_sus_queue") and self._sus_queue:
            idx = self._sus_queue.pop(0)
            return population[idx].copy()

        # Fallback: single pointer (equivalent to roulette for 1 selection)
        min_fitness = np.min(fitness_scores)
        shifted = fitness_scores - min_fitness + 1e-10
        total = np.sum(shifted)
        if total <= 0:
            idx = self._rng.integers(0, len(population))
            return population[idx].copy()

        cumulative = np.cumsum(shifted)
        pointer = self._rng.uniform(0, total)
        idx = np.searchsorted(cumulative, pointer)
        idx = min(idx, len(population) - 1)
        return population[idx].copy()

    def _sus_batch_selection(self, n_parents: int = None) -> List[int]:
        """
        Stochastic Universal Sampling - batch selection with evenly-spaced pointers.

        SUS is theoretically superior to roulette wheel selection:
        - Zero bias: expected number of copies equals expected value
        - Minimum spread: variance in selection is minimal
        - Single random number generates all selections

        Reference: Baker (1987) "Reducing Bias and Inefficiency in the Selection Algorithm"

        Parameters
        ----------
        n_parents : int, optional
            Number of parents to select. Defaults to population_size.

        Returns
        -------
        selected : List[int]
            Indices of selected individuals
        """
        if n_parents is None:
            n_parents = len(self.population_)

        # Shift fitness to positive values
        min_fitness = np.min(self.fitness_scores_)
        shifted = self.fitness_scores_ - min_fitness + 1e-10
        total_fitness = np.sum(shifted)

        if total_fitness <= 0:
            return list(self._rng.integers(0, len(self.population_), size=n_parents))

        spacing = total_fitness / n_parents
        start = self._rng.random() * spacing
        pointers = [start + i * spacing for i in range(n_parents)]

        selected = []
        cumsum = np.cumsum(shifted)
        for pointer in pointers:
            idx = np.searchsorted(cumsum, pointer)
            idx = min(idx, len(self.population_) - 1)
            selected.append(idx)
        return selected

    def _sus_select_multiple(
        self, population: np.ndarray, fitness_scores: np.ndarray, n_select: int
    ) -> List[np.ndarray]:
        """
        Select multiple parents using SUS with evenly spaced pointers.

        This is the full SUS algorithm that selects multiple individuals
        at once with minimal selection bias.

        Parameters
        ----------
        population : np.ndarray
            Population matrix
        fitness_scores : np.ndarray
            Fitness scores
        n_select : int
            Number of individuals to select

        Returns
        -------
        selected : List[np.ndarray]
            List of selected chromosomes
        """
        # Shift fitness to positive values
        min_fitness = np.min(fitness_scores)
        shifted = fitness_scores - min_fitness + 1e-10

        total = np.sum(shifted)
        if total <= 0:
            # Uniform selection if all fitness values are equal
            indices = self._rng.choice(len(population), size=n_select, replace=True)
            return [population[idx].copy() for idx in indices]

        cumulative = np.cumsum(shifted)

        # Distance between pointers
        pointer_distance = total / n_select

        # Single random start point
        start = self._rng.uniform(0, pointer_distance)

        # Generate evenly spaced pointers
        pointers = [start + i * pointer_distance for i in range(n_select)]

        # Select individuals at pointer positions
        selected = []
        for pointer in pointers:
            idx = np.searchsorted(cumulative, pointer)
            idx = min(idx, len(population) - 1)
            selected.append(population[idx].copy())

        return selected

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Perform crossover between two parents using configured method.

        Parameters
        ----------
        parent1 : np.ndarray
            First parent chromosome
        parent2 : np.ndarray
            Second parent chromosome

        Returns
        -------
        offspring1, offspring2 : Tuple[np.ndarray, np.ndarray]
            Two offspring chromosomes
        """
        # Apply crossover with probability (use adaptive rate if enabled)
        if self._rng.random() >= self.current_crossover_rate_:
            # No crossover - return copies of parents
            return parent1.copy(), parent2.copy()

        # Select crossover method
        if self.config.crossover_method == "single_point":
            return self._single_point_crossover(parent1, parent2)
        elif self.config.crossover_method == "two_point":
            return self._two_point_crossover(parent1, parent2)
        elif self.config.crossover_method == "uniform":
            return self._uniform_crossover(parent1, parent2)
        else:
            return self._single_point_crossover(parent1, parent2)

    def _ensure_nonzero(self, child: np.ndarray) -> np.ndarray:
        """Ensure chromosome has at least one bit set to 1."""
        if child.sum() == 0:
            idx = self._rng.integers(0, len(child))
            child[idx] = 1
        return child

    def _single_point_crossover(
        self, parent1: np.ndarray, parent2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Single-point crossover."""
        point = self._rng.integers(1, self.n_features)
        offspring1 = np.concatenate([parent1[:point], parent2[point:]])
        offspring2 = np.concatenate([parent2[:point], parent1[point:]])
        offspring1 = self._ensure_nonzero(offspring1)
        offspring2 = self._ensure_nonzero(offspring2)
        return offspring1, offspring2

    def _two_point_crossover(
        self, parent1: np.ndarray, parent2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Two-point crossover."""
        if self.n_features < 3:
            # Fall back to single-point for very small chromosomes
            return self._single_point_crossover(parent1, parent2)

        points = sorted(self._rng.choice(range(1, self.n_features), size=2, replace=False))
        offspring1 = np.concatenate(
            [parent1[: points[0]], parent2[points[0] : points[1]], parent1[points[1] :]]
        )
        offspring2 = np.concatenate(
            [parent2[: points[0]], parent1[points[0] : points[1]], parent2[points[1] :]]
        )
        offspring1 = self._ensure_nonzero(offspring1)
        offspring2 = self._ensure_nonzero(offspring2)
        return offspring1, offspring2

    def _uniform_crossover(
        self, parent1: np.ndarray, parent2: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Uniform crossover - each gene independently selected."""
        mask = self._rng.random(self.n_features) < 0.5
        offspring1 = np.where(mask, parent1, parent2)
        offspring2 = np.where(mask, parent2, parent1)
        offspring1 = self._ensure_nonzero(offspring1)
        offspring2 = self._ensure_nonzero(offspring2)
        return offspring1, offspring2

    def mutate(self, chromosome: np.ndarray) -> np.ndarray:
        """
        Perform bit-flip mutation on a chromosome.

        Each bit flips with probability mutation_rate.
        Ensures at least one feature remains selected.
        Respects mandatory and forbidden feature constraints.

        When an RL mutation policy has been registered via
        :meth:`set_mutation_policy`, the policy chooses the flips and
        constraints are re-enforced in :meth:`_enforce_chromosome_constraints`.
        With no policy registered the original uniform bit-flip path runs,
        byte-identical to the pre-RL implementation under a fixed seed.

        Parameters
        ----------
        chromosome : np.ndarray
            Chromosome to mutate

        Returns
        -------
        mutated : np.ndarray
            Mutated chromosome
        """
        if self._mutation_policy is not None:
            return self._mutate_with_policy(chromosome)

        mutated = chromosome.copy()

        # Flip each bit with mutation_rate probability (except constrained features)
        for i in range(self.n_features):
            # Skip mandatory and forbidden features
            if i in self.mandatory_indices or i in self.forbidden_indices:
                continue

            if self._rng.random() < self.current_mutation_rate_:
                mutated[i] = 1 - mutated[i]

        # Ensure mandatory features are set
        if self.mandatory_indices:
            mutated[self.mandatory_indices] = 1

        # Ensure forbidden features are unset
        if self.forbidden_indices:
            mutated[self.forbidden_indices] = 0

        # Ensure at least one non-forbidden feature is selected
        selectable_indices = [j for j in range(self.n_features) if j not in self.forbidden_indices]
        if np.sum(mutated[selectable_indices]) == 0 and selectable_indices:
            mutated[self._rng.choice(selectable_indices)] = 1

        # Enforce max_features constraint
        if self.config.max_features is not None:
            n_selected = np.sum(mutated)
            if n_selected > self.config.max_features:
                # Get indices of currently selected features (excluding mandatory)
                selected_indices = np.where(mutated == 1)[0]
                removable_indices = [
                    idx for idx in selected_indices if idx not in self.mandatory_indices
                ]
                # Randomly remove excess features
                n_to_remove = int(n_selected - self.config.max_features)
                if n_to_remove > 0 and len(removable_indices) >= n_to_remove:
                    remove_indices = self._rng.choice(
                        removable_indices, size=n_to_remove, replace=False
                    )
                    mutated[remove_indices] = 0

        return mutated

    def apply_elitism(
        self,
        old_population: np.ndarray,
        old_fitness: np.ndarray,
        new_population: np.ndarray,
        new_fitness: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply elitism by preserving top individuals from old generation.

        Parameters
        ----------
        old_population : np.ndarray
            Previous generation population
        old_fitness : np.ndarray
            Previous generation fitness scores
        new_population : np.ndarray
            New generation population
        new_fitness : np.ndarray
            New generation fitness scores

        Returns
        -------
        final_population, final_fitness : Tuple[np.ndarray, np.ndarray]
            Population and fitness after applying elitism
        """
        n_elite = int(self.config.elitism * self.config.population_size)

        if n_elite == 0:
            return new_population, new_fitness

        # Get indices of top individuals from old population
        elite_indices = np.argsort(old_fitness)[-n_elite:]

        # Replace worst individuals in new population with elite
        worst_indices = np.argsort(new_fitness)[:n_elite]

        new_population[worst_indices] = old_population[elite_indices]
        new_fitness[worst_indices] = old_fitness[elite_indices]

        return new_population, new_fitness

    def check_convergence(self) -> bool:
        """
        Check if the algorithm has converged.

        Convergence is detected when BOTH conditions are met:
        1. Best fitness improvement is below convergence_threshold
           for convergence_patience generations
        2. Population diversity is low (< diversity_threshold if maintain_diversity=True)

        This prevents premature convergence when the population is still diverse
        and exploring the search space.

        Returns
        -------
        converged : bool
            True if converged
        """
        if len(self.fitness_history_) < self.config.convergence_patience + 1:
            return False

        # Get recent fitness values
        recent = self.fitness_history_[-self.config.convergence_patience - 1 :]

        # Check if improvement is below threshold
        improvements = np.diff(recent)
        max_improvement = np.max(improvements) if len(improvements) > 0 else np.inf

        fitness_converged = max_improvement < self.config.convergence_threshold

        # If not tracking diversity, use fitness-only convergence
        if not self.config.maintain_diversity or len(self.diversity_history_) == 0:
            return fitness_converged

        # Check diversity-based convergence
        # Only converge if both fitness AND diversity indicate convergence
        current_diversity = self.diversity_history_[-1]

        # Diversity-based criterion: population must also be converging
        # Use a lower threshold than diversity_threshold to allow earlier stopping
        min_diversity_for_convergence = self.config.diversity_threshold * 0.5

        diversity_low = current_diversity < min_diversity_for_convergence

        # Converge only if fitness is stagnant AND population has low diversity
        # This prevents premature stopping when population is still exploring
        return fitness_converged and diversity_low

    def adapt_rates(self) -> None:
        """
        Adapt mutation and crossover rates based on evolution progress.

        Uses the 1/5 success rule (Rechenberg, 1973):
        - If success rate > 20%: decrease mutation (exploit - making progress)
        - If success rate < 20%: increase mutation (explore - stuck)
        - Max mutation rate capped at 0.3 (above this becomes random search)

        Falls back to variance-based adaptation if 1/5 rule has insufficient data.

        References:
            Rechenberg, I. (1973). Evolutionsstrategie: Optimierung technischer
            Systeme nach Prinzipien der biologischen Evolution.

        Updates self.current_mutation_rate_ and self.current_crossover_rate_.
        """
        if len(self.fitness_history_) < 5:
            # Need at least 5 generations for meaningful adaptation
            return

        # Adapt mutation rate using 1/5 success rule if enough data
        if self.config.adaptive_mutation:
            if len(self._recent_successes) >= 20:
                # Use 1/5 success rule (Rechenberg)
                success_rate = sum(self._recent_successes[-self._success_rate_window :]) / min(
                    len(self._recent_successes), self._success_rate_window
                )

                # 1/5 rule: target 20% success rate
                target_rate = 0.2
                adjustment_factor = 0.85  # How quickly to adjust (c = 0.85 is common)

                if success_rate > target_rate:
                    # Too many successes - decrease mutation (exploit)
                    self.current_mutation_rate_ *= adjustment_factor
                elif success_rate < target_rate:
                    # Too few successes - increase mutation (explore)
                    self.current_mutation_rate_ /= adjustment_factor
                # else: at target, don't change

            else:
                # Fallback: variance-based adaptation
                fitness_variance = (
                    np.var(self.fitness_scores_) if self.fitness_scores_ is not None else 1.0
                )
                recent_history = self.fitness_history_[-5:]
                improvement_rate = (recent_history[-1] - recent_history[0]) / len(recent_history)

                variance_factor = 1.0 / (1.0 + fitness_variance) if fitness_variance > 0 else 1.0
                improvement_factor = (
                    1.0 / (1.0 + abs(improvement_rate)) if improvement_rate != 0 else 1.0
                )

                adaptation = variance_factor * improvement_factor
                self.current_mutation_rate_ = self.initial_mutation_rate_ * (1.0 + 2.0 * adaptation)

            # Bound mutation rate
            self.current_mutation_rate_ = np.clip(self.current_mutation_rate_, 0.001, 0.5)

        # Adapt crossover rate (inverse of mutation - more crossover when exploiting)
        if self.config.adaptive_crossover:
            fitness_variance = (
                np.var(self.fitness_scores_) if self.fitness_scores_ is not None else 1.0
            )
            recent_history = self.fitness_history_[-5:]
            improvement_rate = (recent_history[-1] - recent_history[0]) / len(recent_history)

            variance_factor = 1.0 / (1.0 + fitness_variance) if fitness_variance > 0 else 1.0
            improvement_factor = (
                1.0 / (1.0 + abs(improvement_rate)) if improvement_rate != 0 else 1.0
            )

            # Increase crossover when making progress (low adaptation)
            adaptation = variance_factor * improvement_factor
            self.current_crossover_rate_ = self.initial_crossover_rate_ * (1.0 + adaptation)

            # Bound crossover rate
            self.current_crossover_rate_ = np.clip(self.current_crossover_rate_, 0.5, 0.95)

        # Track rate history
        self.mutation_rate_history_.append(self.current_mutation_rate_)
        self.crossover_rate_history_.append(self.current_crossover_rate_)

    def _track_mutation_success(self, parent_fitness: float, offspring_fitness: float) -> None:
        """
        Track whether a mutation was successful for the 1/5 rule.

        A mutation is considered successful if offspring fitness >= parent fitness.

        Parameters
        ----------
        parent_fitness : float
            Fitness of the parent chromosome
        offspring_fitness : float
            Fitness of the mutated offspring
        """
        success = offspring_fitness >= parent_fitness
        self._recent_successes.append(success)

        # Keep only recent history
        if len(self._recent_successes) > self._success_rate_window * 2:
            self._recent_successes = self._recent_successes[-self._success_rate_window :]

    def calculate_hamming_distance(self, chromosome1: np.ndarray, chromosome2: np.ndarray) -> float:
        """
        Calculate Hamming distance between two binary chromosomes.

        Hamming distance is the number of positions at which bits differ.
        Normalized by chromosome length to get a value in [0, 1].

        Parameters
        ----------
        chromosome1 : np.ndarray
            First chromosome
        chromosome2 : np.ndarray
            Second chromosome

        Returns
        -------
        distance : float
            Normalized Hamming distance in [0, 1]
        """
        return np.sum(chromosome1 != chromosome2) / self.n_features

    def calculate_diversity(self, population: np.ndarray) -> float:
        """
        Calculate population diversity using average pairwise Hamming distance.

        Higher values indicate more diverse population. Uses vectorized
        computation for efficiency.

        Parameters
        ----------
        population : np.ndarray
            Population matrix (population_size × n_features)

        Returns
        -------
        diversity : float
            Average pairwise Hamming distance in [0, 1]
        """
        n = len(population)
        if n <= 1:
            return 0.0

        pop_array = np.asarray(population, dtype=np.uint8)
        # Vectorized pairwise Hamming distance
        diffs = pop_array[:, np.newaxis, :] != pop_array[np.newaxis, :, :]
        distances = diffs.sum(axis=2).astype(float) / pop_array.shape[1]
        # Get upper triangle (exclude diagonal and duplicates)
        triu_idx = np.triu_indices(n, k=1)
        return float(np.mean(distances[triu_idx]))

    def apply_fitness_sharing(
        self, population: np.ndarray, fitness_scores: np.ndarray
    ) -> np.ndarray:
        """
        Apply fitness sharing to maintain diversity.

        Reduces fitness of similar individuals based on their distance.
        Uses a Gaussian sharing function. Vectorized for efficiency.

        Parameters
        ----------
        population : np.ndarray
            Population matrix (population_size × n_features)
        fitness_scores : np.ndarray
            Original fitness scores

        Returns
        -------
        shared_fitness : np.ndarray
            Fitness scores after sharing
        """
        pop_array = np.asarray(population, dtype=np.uint8)
        n = len(pop_array)
        n_feat = pop_array.shape[1]

        # Vectorized pairwise Hamming distances
        diffs = pop_array[:, np.newaxis, :] != pop_array[np.newaxis, :, :]
        distances = diffs.sum(axis=2).astype(float) / n_feat

        # Gaussian sharing function (only where distance < sigma)
        sigma = self.config.fitness_sharing_sigma
        sharing_matrix = np.where(distances < sigma, np.exp(-(distances**2) / (2 * sigma**2)), 0.0)

        # Niche count for each individual (sum of sharing values)
        niche_counts = sharing_matrix.sum(axis=1)

        # Shared fitness = original fitness / niche count
        shared_fitness = np.where(niche_counts > 0, fitness_scores / niche_counts, fitness_scores)

        return shared_fitness

    def evolve(self) -> Tuple[np.ndarray, float, List[float]]:
        """
        Run the genetic algorithm evolution process.

        Returns
        -------
        best_chromosome : np.ndarray
            Best chromosome found
        best_fitness : float
            Fitness of best chromosome
        fitness_history : List[float]
            Best fitness per generation
        """
        # Initialize population
        self.population_ = self.initialize_population()
        self.fitness_scores_ = self.evaluate_population(self.population_)

        # Calculate initial diversity
        if self.config.maintain_diversity:
            initial_diversity = self.calculate_diversity(self.population_)
            self.diversity_history_ = [initial_diversity]
        else:
            self.diversity_history_ = []

        # Track best individual
        best_idx = np.argmax(self.fitness_scores_)
        self.best_chromosome_ = self.population_[best_idx].copy()
        self.best_fitness_ = self.fitness_scores_[best_idx]
        self.fitness_history_ = [self.best_fitness_]

        if self.config.verbose:
            logger.info(f"Generation 0: Best fitness = {self.best_fitness_:.6f}")
            if self.config.maintain_diversity:
                logger.info(f"  Diversity = {initial_diversity:.4f}")

        # Evolution loop
        for generation in range(1, self.config.generations + 1):
            self.n_generations_ = generation

            # Create new population through selection, crossover, and mutation
            new_population = []

            # For SUS, pre-compute batch selection indices
            if self.config.selection_method == "sus":
                self._sus_queue = self._sus_batch_selection(self.config.population_size * 2)

            while len(new_population) < self.config.population_size:
                # Select parents
                parent1 = self.select_parent(self.population_, self.fitness_scores_)
                parent2 = self.select_parent(self.population_, self.fitness_scores_)

                # Crossover
                offspring1, offspring2 = self.crossover(parent1, parent2)

                # Mutation
                offspring1 = self.mutate(offspring1)
                offspring2 = self.mutate(offspring2)

                new_population.append(offspring1)
                if len(new_population) < self.config.population_size:
                    new_population.append(offspring2)

            new_population = np.array(new_population[: self.config.population_size])
            new_fitness = self.evaluate_population(new_population)

            # Apply elitism
            self.population_, self.fitness_scores_ = self.apply_elitism(
                self.population_, self.fitness_scores_, new_population, new_fitness
            )

            # Maintain diversity through fitness sharing if enabled
            if self.config.maintain_diversity:
                current_diversity = self.calculate_diversity(self.population_)
                self.diversity_history_.append(current_diversity)

                # Restore original fitness if it was previously replaced by shared fitness
                if hasattr(self, "_original_fitness_backup"):
                    self.fitness_scores_ = self._original_fitness_backup
                    delattr(self, "_original_fitness_backup")

                # Apply fitness sharing if diversity drops below threshold
                if current_diversity < self.config.diversity_threshold:
                    self.shared_fitness_scores_ = self.apply_fitness_sharing(
                        self.population_, self.fitness_scores_
                    )
                    # Use shared fitness for selection in next generation
                    # (We replace fitness_scores_ temporarily for selection)
                    self._original_fitness_backup = self.fitness_scores_.copy()
                    self.fitness_scores_ = self.shared_fitness_scores_

                    if self.config.verbose and generation % 10 == 0:
                        logger.info(
                            f"  Applied fitness sharing (diversity={current_diversity:.4f})"
                        )
                else:
                    # Reset shared fitness when not needed
                    self.shared_fitness_scores_ = None

            # Update best individual (use original fitness for best tracking)
            actual_fitness = (
                self._original_fitness_backup
                if hasattr(self, "_original_fitness_backup")
                else self.fitness_scores_
            )
            best_idx = np.argmax(actual_fitness)
            if actual_fitness[best_idx] > self.best_fitness_:
                self.best_chromosome_ = self.population_[best_idx].copy()
                self.best_fitness_ = actual_fitness[best_idx]

            self.fitness_history_.append(self.best_fitness_)

            # Call generation callback if provided (for constraint relaxation)
            if self.generation_callback is not None:
                self.generation_callback(generation)

            # Adapt mutation and crossover rates if enabled
            if self.config.adaptive_mutation or self.config.adaptive_crossover:
                self.adapt_rates()

            if self.config.verbose and generation % 10 == 0:
                msg = f"Generation {generation}: Best fitness = {self.best_fitness_:.6f}"
                if self.config.maintain_diversity and len(self.diversity_history_) > 0:
                    msg += f", Diversity = {self.diversity_history_[-1]:.4f}"
                logger.info(msg)

            # Check convergence
            if self.check_convergence():
                self.converged_ = True
                if self.config.verbose:
                    logger.info(f"Converged at generation {generation}")
                break

        if self.config.verbose and not self.converged_:
            logger.info(f"Reached max generations ({self.config.generations})")

        return self.best_chromosome_, self.best_fitness_, self.fitness_history_


@dataclass
class IslandConfig:
    """
    Configuration for island model genetic algorithm.

    Parameters
    ----------
    n_islands : int, default=4
        Number of islands (subpopulations) to evolve in parallel.
        4-8 islands is typical for most problems.
    migration_rate : float, default=0.1
        Proportion of population to migrate (0.05-0.15 is common).
    migration_interval : int, default=10
        Number of generations between migrations (10-20 is typical).
    migration_topology : str, default='ring'
        Topology for migration: 'ring', 'star', 'random', or 'fully_connected'.
        - 'ring': Each island sends to next neighbor (default, simple)
        - 'star': All islands send to central island, which broadcasts
        - 'random': Random source-destination pairs each migration
        - 'fully_connected': All-to-all exchange (expensive)
    selection_policy : str, default='best'
        Policy for selecting migrants: 'best', 'random', or 'tournament'.
        - 'best': Select best individuals as migrants
        - 'random': Random selection
        - 'tournament': Tournament selection among population
    replacement_policy : str, default='worst'
        Policy for replacing individuals with immigrants:
        - 'worst': Replace worst individuals
        - 'random': Random replacement
        - 'tournament': Tournament among worst 50%
    n_jobs : int, default=-1
        Number of parallel jobs for island evolution (-1 = all cores).
        Each island runs on a separate worker.
    """

    n_islands: int = 4
    migration_rate: float = 0.1
    migration_interval: int = 10
    migration_topology: str = "ring"
    selection_policy: str = "best"
    replacement_policy: str = "worst"
    n_jobs: int = -1

    def __post_init__(self):
        """Validate configuration parameters."""
        if self.n_islands < 2:
            raise ValueError("n_islands must be >= 2")
        if not (0 < self.migration_rate <= 0.5):
            raise ValueError("migration_rate must be in (0, 0.5]")
        if self.migration_interval < 1:
            raise ValueError("migration_interval must be >= 1")
        valid_topologies = ["ring", "star", "random", "fully_connected"]
        if self.migration_topology not in valid_topologies:
            raise ValueError(f"migration_topology must be one of {valid_topologies}")
        valid_selection = ["best", "random", "tournament"]
        if self.selection_policy not in valid_selection:
            raise ValueError(f"selection_policy must be one of {valid_selection}")
        valid_replacement = ["worst", "random", "tournament"]
        if self.replacement_policy not in valid_replacement:
            raise ValueError(f"replacement_policy must be one of {valid_replacement}")


def _evolve_island_generations(
    island_idx: int,
    n_features: int,
    fitness_function: Callable,
    ga_config: GAConfig,
    population: np.ndarray,
    fitness_scores: np.ndarray,
    n_generations: int,
    mandatory_indices: List[int],
    forbidden_indices: List[int],
    feature_costs: Optional[np.ndarray],
    max_cost: Optional[float],
) -> Tuple[int, np.ndarray, np.ndarray, float, np.ndarray]:
    """
    Worker function to evolve an island for N generations.

    This is a standalone function (not a method) for joblib pickling.
    NOTE: Keep in sync with GeneticAlgorithm.__init__ and evolve().

    Returns
    -------
    island_idx : int
        Island identifier (for ordering results)
    population : np.ndarray
        Evolved population
    fitness_scores : np.ndarray
        Fitness scores for evolved population
    best_fitness : float
        Best fitness found
    best_chromosome : np.ndarray
        Best chromosome found
    """
    # Create island-specific GA with offset random seed
    island_config = GAConfig(
        population_size=ga_config.population_size,
        generations=n_generations,  # Only evolve for migration interval
        mutation_rate=ga_config.mutation_rate,
        crossover_rate=ga_config.crossover_rate,
        elitism=ga_config.elitism,
        tournament_size=ga_config.tournament_size,
        crossover_method=ga_config.crossover_method,
        selection_method=ga_config.selection_method,
        initial_selection_rate=ga_config.initial_selection_rate,
        min_features=ga_config.min_features,
        max_features=ga_config.max_features,
        convergence_threshold=ga_config.convergence_threshold,
        convergence_patience=n_generations + 1,  # Disable convergence within migration interval
        adaptive_mutation=ga_config.adaptive_mutation,
        adaptive_crossover=ga_config.adaptive_crossover,
        n_jobs=1,  # Sequential within island (already parallelized at island level)
        cache_fitness=ga_config.cache_fitness,
        maintain_diversity=ga_config.maintain_diversity,
        diversity_threshold=ga_config.diversity_threshold,
        fitness_sharing_sigma=ga_config.fitness_sharing_sigma,
        random_state=(
            ga_config.random_state + island_idx * 1000
            if ga_config.random_state is not None
            else None
        ),
        verbose=False,
    )

    # Create GA for this island
    ga = GeneticAlgorithm(
        n_features=n_features,
        fitness_function=fitness_function,
        config=island_config,
        mandatory_indices=mandatory_indices,
        forbidden_indices=forbidden_indices,
        feature_costs=feature_costs,
        max_cost=max_cost,
    )

    # Initialize from existing population (warm start)
    ga.population_ = population.copy()
    ga.fitness_scores_ = fitness_scores.copy()

    # Find initial best
    best_idx = np.argmax(ga.fitness_scores_)
    ga.best_chromosome_ = ga.population_[best_idx].copy()
    ga.best_fitness_ = ga.fitness_scores_[best_idx]
    ga.fitness_history_ = [ga.best_fitness_]

    # Evolution loop (simplified - no verbose, no callbacks)
    for gen in range(n_generations):
        ga.n_generations_ = gen + 1

        # Create new population
        new_population = []
        while len(new_population) < ga.config.population_size:
            parent1 = ga.select_parent(ga.population_, ga.fitness_scores_)
            parent2 = ga.select_parent(ga.population_, ga.fitness_scores_)
            offspring1, offspring2 = ga.crossover(parent1, parent2)
            offspring1 = ga.mutate(offspring1)
            offspring2 = ga.mutate(offspring2)
            new_population.append(offspring1)
            if len(new_population) < ga.config.population_size:
                new_population.append(offspring2)

        new_population = np.array(new_population[: ga.config.population_size])
        new_fitness = ga.evaluate_population(new_population)

        # Apply elitism
        ga.population_, ga.fitness_scores_ = ga.apply_elitism(
            ga.population_, ga.fitness_scores_, new_population, new_fitness
        )

        # Update best
        best_idx = np.argmax(ga.fitness_scores_)
        if ga.fitness_scores_[best_idx] > ga.best_fitness_:
            ga.best_chromosome_ = ga.population_[best_idx].copy()
            ga.best_fitness_ = ga.fitness_scores_[best_idx]

        ga.fitness_history_.append(ga.best_fitness_)

        # Adapt rates if enabled
        if ga.config.adaptive_mutation or ga.config.adaptive_crossover:
            ga.adapt_rates()

    return (
        island_idx,
        ga.population_,
        ga.fitness_scores_,
        ga.best_fitness_,
        ga.best_chromosome_,
    )


class IslandGeneticAlgorithm:
    """
    Island Model Genetic Algorithm for feature selection.

    Implements a coarse-grained parallel GA where multiple subpopulations
    (islands) evolve independently with periodic migration of individuals
    between islands. This provides:

    - **Diversity preservation**: Islands explore different regions of search space
    - **Parallelism**: Islands evolve in parallel on multiple cores
    - **Better global optima**: Migration shares good solutions while maintaining diversity

    Parameters
    ----------
    n_features : int
        Number of features (chromosome length)
    fitness_function : Callable[[np.ndarray], float]
        Function that evaluates a chromosome and returns fitness score
    ga_config : GAConfig, optional
        Configuration for individual island GAs
    island_config : IslandConfig, optional
        Configuration for island model parameters
    mandatory_indices : list, optional
        Indices of features that must always be selected
    forbidden_indices : list, optional
        Indices of features that must never be selected
    feature_costs : ndarray, optional
        Cost array for each feature
    max_cost : float, optional
        Maximum total cost allowed

    Attributes
    ----------
    islands_ : List[np.ndarray]
        Current populations for each island
    island_fitness_ : List[np.ndarray]
        Fitness scores for each island
    best_chromosome_ : np.ndarray
        Best chromosome found across all islands
    best_fitness_ : float
        Best fitness across all islands
    fitness_history_ : List[float]
        Global best fitness per migration epoch
    island_best_history_ : List[List[float]]
        Best fitness per island per migration epoch
    n_migrations_ : int
        Number of migrations performed

    Examples
    --------
    >>> def fitness_fn(chromosome):
    ...     return np.sum(chromosome)  # Simple fitness
    >>>
    >>> ga_config = GAConfig(population_size=50, generations=200)
    >>> island_config = IslandConfig(n_islands=4, migration_interval=20)
    >>>
    >>> island_ga = IslandGeneticAlgorithm(
    ...     n_features=100,
    ...     fitness_function=fitness_fn,
    ...     ga_config=ga_config,
    ...     island_config=island_config
    ... )
    >>> best, fitness, history = island_ga.evolve()
    >>> print(f"Best fitness: {fitness:.4f}")

    References
    ----------
    Cantú-Paz, E. (1998). A Survey of Parallel Genetic Algorithms.
        Calculateurs Parallèles, Réseaux et Systèmes Répartis.
    """

    def __init__(
        self,
        n_features: int,
        fitness_function: Callable[[np.ndarray], float],
        ga_config: Optional[GAConfig] = None,
        island_config: Optional[IslandConfig] = None,
        mandatory_indices: Optional[List[int]] = None,
        forbidden_indices: Optional[List[int]] = None,
        feature_costs: Optional[np.ndarray] = None,
        max_cost: Optional[float] = None,
    ):
        if n_features < 1:
            raise ValueError("n_features must be >= 1")

        self.n_features = n_features
        self.fitness_function = fitness_function
        self.ga_config = ga_config if ga_config is not None else GAConfig()
        self.island_config = island_config if island_config is not None else IslandConfig()

        # Feature constraints
        self.mandatory_indices = mandatory_indices if mandatory_indices is not None else []
        self.forbidden_indices = forbidden_indices if forbidden_indices is not None else []
        self.feature_costs = feature_costs
        self.max_cost = max_cost

        # Use isolated Generator
        self._rng = np.random.default_rng(self.ga_config.random_state)

        # State attributes
        self.islands_: List[np.ndarray] = []
        self.island_fitness_: List[np.ndarray] = []
        self.best_chromosome_: Optional[np.ndarray] = None
        self.best_fitness_: float = -np.inf
        self.fitness_history_: List[float] = []
        self.island_best_history_: List[List[float]] = []
        self.n_migrations_: int = 0
        self.converged_: bool = False
        self.n_generations_: int = 0

    def initialize_islands(self) -> None:
        """
        Initialize all island populations.

        Creates n_islands populations, each with population_size individuals.
        Uses different random seeds for each island to ensure diversity.
        """
        self.islands_ = []
        self.island_fitness_ = []

        for i in range(self.island_config.n_islands):
            # Create island-specific random generator
            seed = (
                self.ga_config.random_state + i * 1000
                if self.ga_config.random_state is not None
                else None
            )
            island_rng = np.random.default_rng(seed)

            # Initialize population using uint8 for memory efficiency
            population = island_rng.integers(
                0, 2, size=(self.ga_config.population_size, self.n_features)
            ).astype(np.uint8)

            # Apply constraints
            for j in range(self.ga_config.population_size):
                if self.mandatory_indices:
                    population[j, self.mandatory_indices] = 1
                if self.forbidden_indices:
                    population[j, self.forbidden_indices] = 0

                # Ensure at least one feature selected
                selectable = [k for k in range(self.n_features) if k not in self.forbidden_indices]
                if np.sum(population[j, selectable]) == 0 and selectable:
                    population[j, island_rng.choice(selectable)] = 1

                # Enforce max_features
                if self.ga_config.max_features is not None:
                    n_selected = np.sum(population[j])
                    if n_selected > self.ga_config.max_features:
                        selected = np.where(population[j] == 1)[0]
                        removable = [idx for idx in selected if idx not in self.mandatory_indices]
                        n_remove = int(n_selected - self.ga_config.max_features)
                        if n_remove > 0 and len(removable) >= n_remove:
                            remove_idx = island_rng.choice(removable, size=n_remove, replace=False)
                            population[j, remove_idx] = 0

            self.islands_.append(population)

            # Evaluate island population
            fitness = np.array([self.fitness_function(c) for c in population])
            self.island_fitness_.append(fitness)

        # Track global best
        self._update_global_best()

    def _update_global_best(self) -> None:
        """Update global best from all islands."""
        for i, (pop, fit) in enumerate(zip(self.islands_, self.island_fitness_)):
            best_idx = np.argmax(fit)
            if fit[best_idx] > self.best_fitness_:
                self.best_fitness_ = fit[best_idx]
                self.best_chromosome_ = pop[best_idx].copy()

    def _select_migrants(
        self, population: np.ndarray, fitness_scores: np.ndarray, n_migrants: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select individuals to migrate based on selection policy.

        Parameters
        ----------
        population : np.ndarray
            Island population
        fitness_scores : np.ndarray
            Fitness scores
        n_migrants : int
            Number of migrants to select

        Returns
        -------
        migrants : np.ndarray
            Selected migrants
        migrant_fitness : np.ndarray
            Fitness of migrants
        """
        if self.island_config.selection_policy == "best":
            # Select best individuals
            indices = np.argsort(fitness_scores)[-n_migrants:]
        elif self.island_config.selection_policy == "random":
            # Random selection
            indices = self._rng.choice(len(population), size=n_migrants, replace=False)
        else:  # tournament
            # Tournament selection
            indices = []
            for _ in range(n_migrants):
                tournament = self._rng.choice(len(population), size=3, replace=False)
                winner = tournament[np.argmax(fitness_scores[tournament])]
                indices.append(winner)
            indices = np.array(indices)

        return population[indices].copy(), fitness_scores[indices].copy()

    def _replace_with_migrants(
        self,
        population: np.ndarray,
        fitness_scores: np.ndarray,
        migrants: np.ndarray,
        migrant_fitness: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Replace individuals in population with migrants.

        Parameters
        ----------
        population : np.ndarray
            Target population
        fitness_scores : np.ndarray
            Target fitness scores
        migrants : np.ndarray
            Incoming migrants
        migrant_fitness : np.ndarray
            Fitness of migrants

        Returns
        -------
        new_population : np.ndarray
            Population after replacement
        new_fitness : np.ndarray
            Fitness after replacement
        """
        n_migrants = len(migrants)

        if self.island_config.replacement_policy == "worst":
            # Replace worst individuals
            indices = np.argsort(fitness_scores)[:n_migrants]
        elif self.island_config.replacement_policy == "random":
            # Random replacement
            indices = self._rng.choice(len(population), size=n_migrants, replace=False)
        else:  # tournament
            # Tournament among worst half
            worst_half = np.argsort(fitness_scores)[: len(population) // 2]
            indices = self._rng.choice(
                worst_half, size=min(n_migrants, len(worst_half)), replace=False
            )

        new_population = population.copy()
        new_fitness = fitness_scores.copy()
        new_population[indices] = migrants[: len(indices)]
        new_fitness[indices] = migrant_fitness[: len(indices)]

        return new_population, new_fitness

    def _get_migration_pairs(self) -> List[Tuple[int, int]]:
        """
        Get source-destination pairs for migration based on topology.

        Returns
        -------
        pairs : List[Tuple[int, int]]
            List of (source_island, dest_island) pairs
        """
        n = self.island_config.n_islands

        if self.island_config.migration_topology == "ring":
            # Ring: i -> (i+1) % n
            return [(i, (i + 1) % n) for i in range(n)]

        elif self.island_config.migration_topology == "star":
            # Star: all send to 0, 0 broadcasts to all
            # First phase: gather at center
            # Second phase: scatter from center
            pairs = [(i, 0) for i in range(1, n)]
            pairs.extend([(0, i) for i in range(1, n)])
            return pairs

        elif self.island_config.migration_topology == "random":
            # Random: random source-dest pairs
            pairs = []
            for i in range(n):
                dest = self._rng.choice([j for j in range(n) if j != i])
                pairs.append((i, dest))
            return pairs

        else:  # fully_connected
            # All-to-all (expensive)
            pairs = []
            for i in range(n):
                for j in range(n):
                    if i != j:
                        pairs.append((i, j))
            return pairs

    def migrate(self) -> None:
        """
        Perform migration between islands according to topology.

        Selects migrants from source islands and inserts them into
        destination islands according to the configured policies.
        """
        n_migrants = max(1, int(self.island_config.migration_rate * self.ga_config.population_size))
        pairs = self._get_migration_pairs()

        # Collect all migrants first (to avoid overwriting issues)
        migration_data = {}  # dest -> list of (migrants, fitness)

        for source, dest in pairs:
            migrants, fit = self._select_migrants(
                self.islands_[source], self.island_fitness_[source], n_migrants
            )
            if dest not in migration_data:
                migration_data[dest] = []
            migration_data[dest].append((migrants, fit))

        # Apply migrations
        for dest, migrant_list in migration_data.items():
            # Combine all migrants for this destination
            all_migrants = np.vstack([m for m, _ in migrant_list])
            all_fitness = np.concatenate([f for _, f in migrant_list])

            # Replace in destination
            self.islands_[dest], self.island_fitness_[dest] = self._replace_with_migrants(
                self.islands_[dest],
                self.island_fitness_[dest],
                all_migrants[:n_migrants],  # Limit to n_migrants per migration
                all_fitness[:n_migrants],
            )

        self.n_migrations_ += 1

    def check_convergence(self) -> bool:
        """
        Check if the island model has converged.

        Convergence is detected when global best fitness has not improved
        significantly for multiple migration epochs.

        Returns
        -------
        converged : bool
            True if converged
        """
        patience_epochs = max(
            3, self.ga_config.convergence_patience // self.island_config.migration_interval
        )

        if len(self.fitness_history_) < patience_epochs + 1:
            return False

        recent = self.fitness_history_[-patience_epochs - 1 :]
        improvements = np.diff(recent)
        max_improvement = np.max(improvements) if len(improvements) > 0 else np.inf

        return max_improvement < self.ga_config.convergence_threshold

    def evolve(self) -> Tuple[np.ndarray, float, List[float]]:
        """
        Run island model evolution.

        Each epoch consists of:
        1. Parallel evolution of all islands for migration_interval generations
        2. Migration between islands
        3. Convergence check

        Returns
        -------
        best_chromosome : np.ndarray
            Best chromosome found across all islands
        best_fitness : float
            Best fitness achieved
        fitness_history : List[float]
            Global best fitness per migration epoch
        """
        from joblib import Parallel, delayed, cpu_count

        from py_core.worker_threads import capped_worker_task

        # Initialize islands
        self.initialize_islands()
        self.fitness_history_ = [self.best_fitness_]
        self.island_best_history_ = [[np.max(f) for f in self.island_fitness_]]

        if self.ga_config.verbose:
            logger.info(
                f"Island GA initialized: {self.island_config.n_islands} islands, "
                f"{self.ga_config.population_size} individuals each"
            )
            logger.info(f"Initial global best: {self.best_fitness_:.6f}")

        # Calculate number of migration epochs
        total_generations = self.ga_config.generations
        n_epochs = (
            total_generations + self.island_config.migration_interval - 1
        ) // self.island_config.migration_interval

        # Determine number of parallel workers
        n_jobs = self.island_config.n_jobs
        if n_jobs == -1:
            n_jobs = min(cpu_count(), self.island_config.n_islands)
        else:
            n_jobs = min(n_jobs, self.island_config.n_islands)

        for epoch in range(n_epochs):
            generations_this_epoch = min(
                self.island_config.migration_interval,
                total_generations - epoch * self.island_config.migration_interval,
            )

            if generations_this_epoch <= 0:
                break

            # Evolve all islands in parallel, with per-worker thread caps
            evolve = capped_worker_task(_evolve_island_generations, n_jobs)
            results = Parallel(n_jobs=n_jobs, backend="loky")(
                delayed(evolve)(
                    i,
                    self.n_features,
                    self.fitness_function,
                    self.ga_config,
                    self.islands_[i],
                    self.island_fitness_[i],
                    generations_this_epoch,
                    self.mandatory_indices,
                    self.forbidden_indices,
                    self.feature_costs,
                    self.max_cost,
                )
                for i in range(self.island_config.n_islands)
            )

            # Update islands from results
            for island_idx, pop, fit, best_fit, best_chrom in results:
                self.islands_[island_idx] = pop
                self.island_fitness_[island_idx] = fit
                if best_fit > self.best_fitness_:
                    self.best_fitness_ = best_fit
                    self.best_chromosome_ = best_chrom.copy()

            self.n_generations_ = (epoch + 1) * self.island_config.migration_interval

            # Record history
            self.fitness_history_.append(self.best_fitness_)
            self.island_best_history_.append([np.max(f) for f in self.island_fitness_])

            if self.ga_config.verbose:
                island_bests = [np.max(f) for f in self.island_fitness_]
                logger.info(
                    f"Epoch {epoch + 1}/{n_epochs} (gen {self.n_generations_}): "
                    f"Global best = {self.best_fitness_:.6f}, "
                    f"Island bests = {[f'{b:.4f}' for b in island_bests]}"
                )

            # Perform migration (except after last epoch)
            if epoch < n_epochs - 1:
                self.migrate()
                if self.ga_config.verbose:
                    logger.info(f"  Migration {self.n_migrations_} complete")

            # Check convergence
            if self.check_convergence():
                self.converged_ = True
                if self.ga_config.verbose:
                    logger.info(f"Converged at epoch {epoch + 1}")
                break

        if self.ga_config.verbose and not self.converged_:
            logger.info(f"Completed {n_epochs} epochs ({self.n_generations_} generations)")

        return self.best_chromosome_, self.best_fitness_, self.fitness_history_

    def get_island_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about island populations.

        Returns
        -------
        stats : Dict[str, Any]
            Dictionary with island statistics including:
            - 'island_best_fitness': Best fitness per island
            - 'island_mean_fitness': Mean fitness per island
            - 'island_diversity': Diversity (unique chromosomes) per island
            - 'global_best_fitness': Overall best fitness
            - 'n_migrations': Number of migrations performed
        """
        island_bests = [np.max(f) for f in self.island_fitness_]
        island_means = [np.mean(f) for f in self.island_fitness_]

        # Calculate diversity as proportion of unique chromosomes
        island_diversity = []
        for pop in self.islands_:
            unique = len(set(tuple(c) for c in pop))
            island_diversity.append(unique / len(pop))

        return {
            "island_best_fitness": island_bests,
            "island_mean_fitness": island_means,
            "island_diversity": island_diversity,
            "global_best_fitness": self.best_fitness_,
            "n_migrations": self.n_migrations_,
            "n_generations": self.n_generations_,
        }
