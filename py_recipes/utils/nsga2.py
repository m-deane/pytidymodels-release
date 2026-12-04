"""
NSGA-II (Non-dominated Sorting Genetic Algorithm II) for multi-objective optimization.

This module implements the NSGA-II algorithm for optimizing multiple objectives
simultaneously, maintaining a diverse set of Pareto-optimal solutions.

Key Features:
- Fast non-dominated sorting O(MN²)
- Crowding distance for diversity preservation
- Hypervolume indicator for convergence monitoring
- Binary tournament selection with rank and crowding comparison

References:
    Deb, K., et al. (2002). "A fast and elitist multiobjective genetic algorithm: NSGA-II."
    IEEE Transactions on Evolutionary Computation, 6(2), 182-197.
"""

import numpy as np
from typing import Callable, Optional, List, Tuple, Any, Dict
from dataclasses import dataclass


def _filter_non_dominated_2d(points: np.ndarray) -> np.ndarray:
    """
    Filter to non-dominated points only for 2D objectives.

    Parameters
    ----------
    points : np.ndarray
        Points in objective space (n_points x 2)

    Returns
    -------
    np.ndarray
        Non-dominated subset of points
    """
    if len(points) <= 1:
        return points

    n = len(points)
    is_dominated = np.zeros(n, dtype=bool)

    for i in range(n):
        if is_dominated[i]:
            continue
        for j in range(n):
            if i == j or is_dominated[j]:
                continue
            # j dominates i if j <= i in all objectives and j < i in at least one
            if np.all(points[j] <= points[i]) and np.any(points[j] < points[i]):
                is_dominated[i] = True
                break

    return points[~is_dominated]


def dominates(obj_values_a: np.ndarray, obj_values_b: np.ndarray) -> bool:
    """
    Check if solution A dominates solution B (Pareto dominance, minimize convention).

    A dominates B if A is no worse than B in all objectives and strictly better
    in at least one. All objectives are assumed to follow a minimization
    convention (lower is better).

    Parameters
    ----------
    obj_values_a : np.ndarray
        Objective values for solution A.
    obj_values_b : np.ndarray
        Objective values for solution B.

    Returns
    -------
    bool
        True if A dominates B.
    """
    no_worse = np.all(obj_values_a <= obj_values_b)
    strictly_better = np.any(obj_values_a < obj_values_b)
    return bool(no_worse and strictly_better)


def fast_non_dominated_sort(
    objective_values: np.ndarray,
) -> Tuple[List[List[int]], np.ndarray]:
    """
    Fast non-dominated sorting algorithm from the NSGA-II paper (Deb et al. 2002).

    Standalone, model-agnostic implementation. Assigns a Pareto rank to each row
    of ``objective_values``:

    - Rank 0: non-dominated solutions (the Pareto front)
    - Rank 1: solutions dominated only by rank-0 solutions
    - Rank k: solutions dominated only by solutions of rank < k

    All objectives follow a **minimization** convention (lower is better); callers
    that have a maximize objective should negate it before calling this function.

    This is the pure sorting routine used both by :class:`NSGAII` (via the thin
    instance-method wrapper of the same name) and by model-level Pareto helpers
    such as ``WorkflowSetResults.pareto``. Extracting it to module level lets
    those callers compute Pareto fronts directly from a pre-computed objective
    matrix without instantiating an NSGAII object.

    Parameters
    ----------
    objective_values : np.ndarray
        Objective values for all solutions (n_solutions x n_objectives), in
        minimize-everything convention.

    Returns
    -------
    fronts : List[List[int]]
        List of fronts, where each front is a list of solution indices.
    ranks : np.ndarray
        Pareto rank for each solution (0 = best/non-dominated).
    """
    objective_values = np.asarray(objective_values, dtype=float)
    n_solutions = len(objective_values)
    if n_solutions == 0:
        return [[]], np.zeros(0, dtype=int)

    domination_counts = np.zeros(n_solutions, dtype=int)  # how many dominate i
    dominated_solutions = [[] for _ in range(n_solutions)]  # who i dominates
    ranks = np.zeros(n_solutions, dtype=int)
    fronts: List[List[int]] = [[]]

    # Build domination relationships (pairwise, O(MN^2))
    for i in range(n_solutions):
        for j in range(i + 1, n_solutions):
            if dominates(objective_values[i], objective_values[j]):
                dominated_solutions[i].append(j)
                domination_counts[j] += 1
            elif dominates(objective_values[j], objective_values[i]):
                dominated_solutions[j].append(i)
                domination_counts[i] += 1

    # First front: non-dominated solutions
    for i in range(n_solutions):
        if domination_counts[i] == 0:
            ranks[i] = 0
            fronts[0].append(i)

    # Remaining fronts
    current_front = 0
    while len(fronts[current_front]) > 0:
        next_front: List[int] = []
        for i in fronts[current_front]:
            for j in dominated_solutions[i]:
                domination_counts[j] -= 1
                if domination_counts[j] == 0:
                    ranks[j] = current_front + 1
                    next_front.append(j)
        current_front += 1
        if len(next_front) > 0:
            fronts.append(next_front)
        else:
            break

    return fronts, ranks


def calculate_hypervolume_2d(pareto_front: np.ndarray, reference_point: np.ndarray) -> float:
    """
    Calculate 2D hypervolume indicator for a Pareto front.

    The hypervolume indicator measures the volume of objective space that is
    dominated by the Pareto front, bounded by a reference point. Higher
    hypervolume indicates better Pareto front quality.

    Parameters
    ----------
    pareto_front : np.ndarray
        Pareto front solutions (n_solutions x 2 objectives)
    reference_point : np.ndarray
        Reference point (nadir point) that bounds the hypervolume

    Returns
    -------
    hypervolume : float
        Hypervolume indicator value

    Notes
    -----
    For 2D, uses the efficient O(n log n) sweep algorithm.
    Input is filtered to non-dominated points before the sweep.
    """
    if len(pareto_front) == 0:
        return 0.0

    if pareto_front.shape[1] != 2:
        raise ValueError("2D hypervolume requires exactly 2 objectives")

    # Filter out points dominated by reference point
    valid_mask = np.all(pareto_front < reference_point, axis=1)
    points = pareto_front[valid_mask]

    if len(points) == 0:
        return 0.0

    # Filter to non-dominated points only (H3 fix)
    points = _filter_non_dominated_2d(points)

    if len(points) == 0:
        return 0.0

    # Sort by first objective
    sorted_indices = np.argsort(points[:, 0])
    sorted_points = points[sorted_indices]

    # Calculate hypervolume using "sweeping" method
    hypervolume = 0.0

    for i in range(len(sorted_points)):
        x = sorted_points[i, 0]
        y = sorted_points[i, 1]

        if i == 0:
            # First point
            hypervolume += (reference_point[0] - x) * (reference_point[1] - y)
        else:
            # Add rectangle from this point to reference
            height = reference_point[1] - y
            width = reference_point[0] - x

            # Subtract overlap with previous rectangle
            prev_y = sorted_points[i - 1, 1]
            prev_height = reference_point[1] - prev_y

            # Current contribution
            if height > prev_height:
                # This point contributes new area
                hypervolume += width * (height - prev_height)

    return hypervolume


def calculate_hypervolume(pareto_front: np.ndarray, reference_point: np.ndarray = None) -> float:
    """
    Calculate hypervolume indicator for a Pareto front.

    The hypervolume indicator measures the volume of objective space that is
    dominated by the Pareto front. It is the gold standard metric for
    multi-objective optimization quality.

    Parameters
    ----------
    pareto_front : np.ndarray
        Pareto front solutions (n_solutions x n_objectives)
    reference_point : np.ndarray, optional
        Reference point (nadir point). If None, uses max of each objective + 10%

    Returns
    -------
    hypervolume : float
        Hypervolume indicator value (higher is better)

    Notes
    -----
    For 2D problems, uses efficient O(n log n) sweep algorithm.
    For >2 objectives, uses Monte Carlo estimation. For exact results with
    many objectives, consider external libraries such as pygmo or deap.
    """
    if len(pareto_front) == 0:
        return 0.0

    n_objectives = pareto_front.shape[1]

    # Set default reference point if not provided
    if reference_point is None:
        # Use max of each objective + 10% margin
        reference_point = np.max(pareto_front, axis=0) * 1.1 + 0.1

    # Use efficient 2D algorithm
    if n_objectives == 2:
        return calculate_hypervolume_2d(pareto_front, reference_point)

    # For 3+ objectives, use Monte Carlo estimation
    # The inclusion-exclusion method is only approximate for >2 points
    # and incorrect for higher-order overlaps, so Monte Carlo is preferred.
    return _hypervolume_monte_carlo(pareto_front, reference_point, n_samples=10000)


def _hypervolume_inclusion_exclusion(
    pareto_front: np.ndarray, reference_point: np.ndarray
) -> float:
    """
    Calculate hypervolume using inclusion-exclusion principle.

    .. deprecated::
        This method is approximate and only handles pairwise overlaps correctly.
        For >2 points with >2 objectives, higher-order overlaps are not properly
        accounted for. Use ``_hypervolume_monte_carlo`` or ``calculate_hypervolume``
        instead. Kept for internal/backward-compatibility use only.

    Parameters
    ----------
    pareto_front : np.ndarray
        Pareto front solutions
    reference_point : np.ndarray
        Reference point

    Returns
    -------
    hypervolume : float
        Approximate hypervolume (exact only for 1-2 points).
    """
    n_points = len(pareto_front)
    n_obj = pareto_front.shape[1]

    if n_points == 0:
        return 0.0

    if n_points == 1:
        # Single point: hypervolume is the "box" from point to reference
        point = pareto_front[0]
        if np.all(point < reference_point):
            return np.prod(reference_point - point)
        return 0.0

    # For larger fronts, use Monte Carlo approximation for efficiency
    if n_points > 30 or n_obj > 4:
        return _hypervolume_monte_carlo(pareto_front, reference_point, n_samples=10000)

    # Recursive inclusion-exclusion
    # HV = HV(first n-1 points) + contribution of nth point - overlap
    total_hv = 0.0

    # Calculate contribution of each point
    for i, point in enumerate(pareto_front):
        if np.all(point < reference_point):
            # Exclusive contribution of this point
            exclusive_box = np.prod(reference_point - point)

            # Subtract overlaps with other points
            overlaps = 0.0
            for j, other in enumerate(pareto_front):
                if i != j:
                    # Calculate overlap box
                    overlap_corner = np.maximum(point, other)
                    if np.all(overlap_corner < reference_point):
                        overlap_vol = np.prod(reference_point - overlap_corner)
                        overlaps += overlap_vol

            # Each overlap is counted twice, so divide by 2
            # This is an approximation for higher-order overlaps
            total_hv += exclusive_box - overlaps / 2

    return max(0.0, total_hv)


def _hypervolume_monte_carlo(
    pareto_front: np.ndarray,
    reference_point: np.ndarray,
    n_samples: int = 10000,
    rng: np.random.Generator = None,
) -> float:
    """
    Estimate hypervolume using Monte Carlo sampling.

    Generates random points in the bounded region and counts
    what fraction are dominated by the Pareto front.

    Parameters
    ----------
    pareto_front : np.ndarray
        Pareto front solutions
    reference_point : np.ndarray
        Reference point
    n_samples : int
        Number of random samples
    rng : np.random.Generator, optional
        Random number generator instance. If None, creates one with seed 42.

    Returns
    -------
    hypervolume : float
        Estimated hypervolume
    """
    # Find bounding box
    lower_bound = np.min(pareto_front, axis=0)

    # Total volume of bounding box
    total_volume = np.prod(reference_point - lower_bound)

    if total_volume <= 0:
        return 0.0

    # Use provided RNG or create a new one with default seed
    if rng is None:
        rng = np.random.default_rng(42)

    random_points = rng.uniform(
        low=lower_bound, high=reference_point, size=(n_samples, pareto_front.shape[1])
    )

    # Count points dominated by Pareto front
    dominated_count = 0
    for point in random_points:
        # Check if any Pareto solution dominates this point
        for solution in pareto_front:
            if np.all(solution <= point):
                dominated_count += 1
                break

    # Estimate hypervolume
    dominated_fraction = dominated_count / n_samples
    return dominated_fraction * total_volume


@dataclass
class NSGA2Config:
    """Configuration for NSGA-II parameters."""

    population_size: int = 100  # Should be even for NSGA-II
    generations: int = 100
    mutation_rate: float = 0.1
    crossover_rate: float = 0.9
    tournament_size: int = 2  # Binary tournament is standard for NSGA-II
    min_features: int = 1  # Minimum features to select
    max_features: Optional[int] = None  # Maximum features to select (None = no limit)
    random_state: Optional[int] = None
    verbose: bool = False

    def __post_init__(self):
        """Validate configuration parameters."""
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4")
        if self.population_size % 2 != 0:
            raise ValueError("population_size must be even for NSGA-II")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not (0 <= self.mutation_rate <= 1):
            raise ValueError("mutation_rate must be in [0, 1]")
        if not (0 <= self.crossover_rate <= 1):
            raise ValueError("crossover_rate must be in [0, 1]")
        if self.tournament_size < 2:
            raise ValueError("tournament_size must be >= 2")
        if self.min_features < 1:
            raise ValueError("min_features must be >= 1")
        if self.max_features is not None:
            if self.max_features < 1:
                raise ValueError("max_features must be >= 1")
            if self.max_features < self.min_features:
                raise ValueError("max_features must be >= min_features")


class NSGAII:
    """
    NSGA-II (Non-dominated Sorting Genetic Algorithm II) for multi-objective optimization.

    This class implements the NSGA-II algorithm for optimizing multiple objectives
    simultaneously. It maintains a diverse set of Pareto-optimal solutions.

    Parameters
    ----------
    n_features : int
        Number of features (chromosome length)
    objective_functions : List[Callable[[np.ndarray], float]]
        List of objective functions. Each function evaluates a chromosome and returns
        a score. Convention: minimization (lower is better) for all objectives.
    config : NSGA2Config, optional
        Configuration parameters for NSGA-II

    Attributes
    ----------
    population_ : np.ndarray
        Current population of chromosomes (shape: population_size × n_features)
    objective_values_ : np.ndarray
        Objective values for current population (shape: population_size × n_objectives)
    pareto_front_ : List[int]
        Indices of solutions in the first Pareto front (rank 0)
    ranks_ : np.ndarray
        Pareto rank for each solution (0 = best)
    crowding_distances_ : np.ndarray
        Crowding distance for each solution (higher = more diverse)
    n_generations_ : int
        Number of generations executed

    Examples
    --------
    >>> def obj1(chromosome):
    ...     # Minimize number of features
    ...     return np.sum(chromosome)
    >>>
    >>> def obj2(chromosome):
    ...     # Minimize error (simulated)
    ...     return 1.0 / (np.sum(chromosome) + 1)
    >>>
    >>> nsga2 = NSGAII(n_features=10, objective_functions=[obj1, obj2])
    >>> pareto_front, obj_values = nsga2.evolve()
    """

    def __init__(
        self,
        n_features: int,
        objective_functions: List[Callable[[np.ndarray], float]],
        config: Optional[NSGA2Config] = None,
    ):
        self.n_features = n_features
        self.objective_functions = objective_functions
        self.n_objectives = len(objective_functions)
        self.config = config if config is not None else NSGA2Config()

        if self.n_objectives < 2:
            raise ValueError("NSGA-II requires at least 2 objective functions")

        # Use isolated Generator instead of global seed
        # This prevents affecting other random operations in the program
        if self.config.random_state is not None:
            self._rng = np.random.default_rng(self.config.random_state)
        else:
            self._rng = np.random.default_rng()

        # Initialize state
        self.population_ = None
        self.objective_values_ = None
        self.ranks_ = None
        self.crowding_distances_ = None
        self.pareto_front_ = []
        self.n_generations_ = 0

    def initialize_population(self) -> np.ndarray:
        """
        Initialize random population with feature count constraints.

        Returns
        -------
        np.ndarray
            Initial population (population_size x n_features)
        """
        population = self._rng.integers(
            0, 2, size=(self.config.population_size, self.n_features), dtype=np.uint8
        )

        # Enforce min/max features constraints on each chromosome
        for i in range(len(population)):
            n_selected = np.sum(population[i])

            # Enforce min_features constraint
            if n_selected < self.config.min_features:
                # Add random features to meet minimum
                unselected_indices = np.where(population[i] == 0)[0]
                n_to_add = self.config.min_features - int(n_selected)
                if len(unselected_indices) >= n_to_add:
                    add_indices = self._rng.choice(unselected_indices, size=n_to_add, replace=False)
                    population[i, add_indices] = 1

            # Enforce max_features constraint
            if self.config.max_features is not None:
                n_selected = np.sum(population[i])
                if n_selected > self.config.max_features:
                    # Remove random features to meet maximum
                    selected_indices = np.where(population[i] == 1)[0]
                    n_to_remove = int(n_selected - self.config.max_features)
                    if len(selected_indices) >= n_to_remove:
                        remove_indices = self._rng.choice(
                            selected_indices, size=n_to_remove, replace=False
                        )
                        population[i, remove_indices] = 0

        return population

    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """
        Evaluate all objectives for each chromosome in the population.

        Parameters
        ----------
        population : np.ndarray
            Population to evaluate (population_size × n_features)

        Returns
        -------
        np.ndarray
            Objective values (population_size × n_objectives)
        """
        objective_values = np.zeros((len(population), self.n_objectives))

        for i, chromosome in enumerate(population):
            for j, obj_fn in enumerate(self.objective_functions):
                objective_values[i, j] = obj_fn(chromosome)

        return objective_values

    def dominates(self, obj_values_a: np.ndarray, obj_values_b: np.ndarray) -> bool:
        """
        Check if solution A dominates solution B (Pareto dominance).

        A dominates B if:
        - A is no worse than B in all objectives
        - A is strictly better than B in at least one objective

        Parameters
        ----------
        obj_values_a : np.ndarray
            Objective values for solution A
        obj_values_b : np.ndarray
            Objective values for solution B

        Returns
        -------
        bool
            True if A dominates B
        """
        # All objectives must be no worse (<=) and at least one strictly better (<)
        no_worse = np.all(obj_values_a <= obj_values_b)
        strictly_better = np.any(obj_values_a < obj_values_b)
        return no_worse and strictly_better

    def fast_non_dominated_sort(
        self, objective_values: np.ndarray
    ) -> Tuple[List[List[int]], np.ndarray]:
        """
        Fast non-dominated sorting algorithm from NSGA-II paper.

        This assigns a Pareto rank to each solution:
        - Rank 0: non-dominated solutions (Pareto front)
        - Rank 1: solutions dominated only by rank 0
        - Rank 2: solutions dominated only by rank 0 or 1
        - ...

        Parameters
        ----------
        objective_values : np.ndarray
            Objective values for all solutions (n_solutions × n_objectives)

        Returns
        -------
        fronts : List[List[int]]
            List of fronts, where each front is a list of solution indices
        ranks : np.ndarray
            Pareto rank for each solution

        Notes
        -----
        This is a thin wrapper around the module-level
        :func:`fast_non_dominated_sort`, which contains the shared sorting logic
        so that model-level Pareto helpers can reuse it without instantiating an
        NSGAII object. The behaviour is identical.
        """
        return fast_non_dominated_sort(objective_values)

    def calculate_crowding_distance(
        self, objective_values: np.ndarray, front_indices: List[int]
    ) -> np.ndarray:
        """
        Calculate crowding distance for solutions in a Pareto front.

        Crowding distance measures how close a solution is to its neighbors.
        Higher values indicate more isolated solutions (better for diversity).

        Parameters
        ----------
        objective_values : np.ndarray
            Objective values for all solutions
        front_indices : List[int]
            Indices of solutions in this front

        Returns
        -------
        np.ndarray
            Crowding distances for all solutions (infinity for boundary points)
        """
        n_solutions = len(objective_values)
        n_front = len(front_indices)
        distances = np.zeros(n_solutions)

        if n_front <= 2:
            # Boundary solutions get infinite distance
            for idx in front_indices:
                distances[idx] = np.inf
            return distances

        # Calculate crowding distance for each objective
        for obj_idx in range(self.n_objectives):
            # Sort front by this objective
            sorted_indices = sorted(front_indices, key=lambda i: objective_values[i, obj_idx])

            # Boundary solutions get infinite distance
            distances[sorted_indices[0]] = np.inf
            distances[sorted_indices[-1]] = np.inf

            # Normalize by objective range
            obj_min = objective_values[sorted_indices[0], obj_idx]
            obj_max = objective_values[sorted_indices[-1], obj_idx]
            obj_range = obj_max - obj_min

            # Use epsilon to avoid division by zero or very small values
            eps = np.finfo(float).eps
            if obj_range < eps:
                continue  # Skip if all values are effectively the same

            # Calculate distance for interior points
            for i in range(1, n_front - 1):
                idx = sorted_indices[i]
                idx_prev = sorted_indices[i - 1]
                idx_next = sorted_indices[i + 1]

                distance = (
                    objective_values[idx_next, obj_idx] - objective_values[idx_prev, obj_idx]
                ) / obj_range
                distances[idx] += distance

        return distances

    def binary_tournament_selection(
        self, population: np.ndarray, ranks: np.ndarray, crowding_distances: np.ndarray
    ) -> np.ndarray:
        """
        Binary tournament selection using rank and crowding distance.

        Selects better solution based on:
        1. Lower rank (better Pareto front)
        2. If same rank, higher crowding distance (more diverse)

        Parameters
        ----------
        population : np.ndarray
            Current population
        ranks : np.ndarray
            Pareto ranks
        crowding_distances : np.ndarray
            Crowding distances

        Returns
        -------
        np.ndarray
            Selected chromosome
        """
        # Select two random indices
        idx1, idx2 = self._rng.choice(len(population), size=2, replace=False)

        # Compare by rank first
        if ranks[idx1] < ranks[idx2]:
            return population[idx1].copy()
        elif ranks[idx2] < ranks[idx1]:
            return population[idx2].copy()
        else:
            # Same rank: compare by crowding distance (higher is better)
            if crowding_distances[idx1] > crowding_distances[idx2]:
                return population[idx1].copy()
            else:
                return population[idx2].copy()

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Single-point crossover.

        Parameters
        ----------
        parent1 : np.ndarray
            First parent chromosome
        parent2 : np.ndarray
            Second parent chromosome

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Two offspring chromosomes
        """
        if self._rng.random() < self.config.crossover_rate:
            point = self._rng.integers(1, self.n_features)
            child1 = np.concatenate([parent1[:point], parent2[point:]])
            child2 = np.concatenate([parent2[:point], parent1[point:]])
            return child1, child2
        else:
            return parent1.copy(), parent2.copy()

    def mutate(self, chromosome: np.ndarray) -> np.ndarray:
        """
        Bit-flip mutation with feature count constraints.

        Parameters
        ----------
        chromosome : np.ndarray
            Chromosome to mutate

        Returns
        -------
        np.ndarray
            Mutated chromosome
        """
        mutated = chromosome.copy()
        for i in range(len(mutated)):
            if self._rng.random() < self.config.mutation_rate:
                mutated[i] = 1 - mutated[i]  # Flip bit

        n_selected = np.sum(mutated)

        # Enforce min_features constraint
        if n_selected < self.config.min_features:
            unselected_indices = np.where(mutated == 0)[0]
            n_to_add = self.config.min_features - int(n_selected)
            if len(unselected_indices) >= n_to_add:
                add_indices = self._rng.choice(unselected_indices, size=n_to_add, replace=False)
                mutated[add_indices] = 1

        # Enforce max_features constraint
        if self.config.max_features is not None:
            n_selected = np.sum(mutated)
            if n_selected > self.config.max_features:
                selected_indices = np.where(mutated == 1)[0]
                n_to_remove = int(n_selected - self.config.max_features)
                if len(selected_indices) >= n_to_remove:
                    remove_indices = self._rng.choice(
                        selected_indices, size=n_to_remove, replace=False
                    )
                    mutated[remove_indices] = 0

        return mutated

    def create_offspring_population(
        self, population: np.ndarray, ranks: np.ndarray, crowding_distances: np.ndarray
    ) -> np.ndarray:
        """
        Create offspring population using selection, crossover, and mutation.

        Parameters
        ----------
        population : np.ndarray
            Parent population
        ranks : np.ndarray
            Pareto ranks
        crowding_distances : np.ndarray
            Crowding distances

        Returns
        -------
        np.ndarray
            Offspring population (same size as parent population)
        """
        offspring = []
        n_offspring_needed = len(population)

        while len(offspring) < n_offspring_needed:
            # Select two parents
            parent1 = self.binary_tournament_selection(population, ranks, crowding_distances)
            parent2 = self.binary_tournament_selection(population, ranks, crowding_distances)

            # Crossover
            child1, child2 = self.crossover(parent1, parent2)

            # Mutation
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)

            offspring.append(child1)
            if len(offspring) < n_offspring_needed:
                offspring.append(child2)

        return np.array(offspring[:n_offspring_needed], dtype=np.uint8)

    def environmental_selection(
        self, combined_population: np.ndarray, combined_objectives: np.ndarray, target_size: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select next generation using non-dominated sorting and crowding distance.

        Parameters
        ----------
        combined_population : np.ndarray
            Combined parent + offspring population
        combined_objectives : np.ndarray
            Objective values for combined population
        target_size : int
            Desired population size

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            Selected population and their objective values
        """
        # Perform non-dominated sorting
        fronts, ranks = self.fast_non_dominated_sort(combined_objectives)

        # Calculate crowding distances
        crowding_distances = np.zeros(len(combined_population))
        for front in fronts:
            distances = self.calculate_crowding_distance(combined_objectives, front)
            crowding_distances += distances

        # Select individuals for next generation
        next_population = []
        next_objectives = []
        front_idx = 0

        while len(next_population) < target_size and front_idx < len(fronts):
            front = fronts[front_idx]

            if len(next_population) + len(front) <= target_size:
                # Include entire front
                for idx in front:
                    next_population.append(combined_population[idx])
                    next_objectives.append(combined_objectives[idx])
            else:
                # Include only part of front (select by crowding distance)
                remaining = target_size - len(next_population)
                front_crowding = [(idx, crowding_distances[idx]) for idx in front]
                front_crowding.sort(key=lambda x: x[1], reverse=True)  # Higher distance first

                for idx, _ in front_crowding[:remaining]:
                    next_population.append(combined_population[idx])
                    next_objectives.append(combined_objectives[idx])

            front_idx += 1

        return np.array(next_population), np.array(next_objectives)

    def evolve(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Run the NSGA-II algorithm.

        Returns
        -------
        pareto_population : np.ndarray
            Solutions in the final Pareto front (first front)
        pareto_objectives : np.ndarray
            Objective values for Pareto front solutions
        pareto_indices : List[int]
            Indices of Pareto front solutions in final population
        """
        # Initialize population
        self.population_ = self.initialize_population()
        self.objective_values_ = self.evaluate_population(self.population_)

        # Main evolution loop
        for generation in range(self.config.generations):
            self.n_generations_ = generation + 1

            # Non-dominated sorting and crowding distance
            fronts, self.ranks_ = self.fast_non_dominated_sort(self.objective_values_)
            self.crowding_distances_ = np.zeros(len(self.population_))
            for front in fronts:
                distances = self.calculate_crowding_distance(self.objective_values_, front)
                self.crowding_distances_ += distances

            # Create offspring population
            offspring = self.create_offspring_population(
                self.population_, self.ranks_, self.crowding_distances_
            )
            offspring_objectives = self.evaluate_population(offspring)

            # Combine parent and offspring
            combined_population = np.vstack([self.population_, offspring])
            combined_objectives = np.vstack([self.objective_values_, offspring_objectives])

            # Environmental selection
            self.population_, self.objective_values_ = self.environmental_selection(
                combined_population, combined_objectives, self.config.population_size
            )

            if self.config.verbose and generation % 10 == 0:
                print(f"Generation {generation}: Pareto front size = {len(fronts[0])}")

        # Final non-dominated sorting to get Pareto front
        fronts, self.ranks_ = self.fast_non_dominated_sort(self.objective_values_)
        self.pareto_front_ = fronts[0]

        # Extract Pareto front solutions
        pareto_population = self.population_[self.pareto_front_]
        pareto_objectives = self.objective_values_[self.pareto_front_]

        if self.config.verbose:
            print(f"Final Pareto front size: {len(self.pareto_front_)}")

        return pareto_population, pareto_objectives, self.pareto_front_


def _adaptive_divisions(n_objectives: int, n_divisions: int, population_size: int) -> int:
    """
    Compute adaptive number of divisions for Das-Dennis reference points.

    When n_objectives > 3, reduces divisions to keep the number of reference
    points below 2 * population_size, preventing combinatorial explosion.

    Parameters
    ----------
    n_objectives : int
        Number of objectives
    n_divisions : int
        Requested number of divisions
    population_size : int
        Population size for the algorithm

    Returns
    -------
    int
        Adjusted number of divisions
    """
    from math import comb

    target = 2 * population_size
    # Start from a small value and increase until we'd exceed the target
    best = 1
    for h in range(1, n_divisions + 1):
        n_points = comb(h + n_objectives - 1, n_objectives - 1)
        if n_points <= target:
            best = h
        else:
            break
    return best


def generate_reference_points(n_objectives: int, n_divisions: int) -> np.ndarray:
    """
    Generate structured reference points using Das-Dennis method.

    Creates uniformly distributed reference points on a simplex in
    the objective space. These points guide NSGA-III's diversity
    preservation mechanism.

    Parameters
    ----------
    n_objectives : int
        Number of objectives (M)
    n_divisions : int
        Number of divisions along each axis (H).
        Total reference points = C(H+M-1, M-1)

    Returns
    -------
    reference_points : np.ndarray
        Reference points (n_points × n_objectives)

    Notes
    -----
    The Das-Dennis method generates reference points on the unit simplex
    where all coordinates sum to 1. For M=3 and H=4:
    - Points like (1, 0, 0), (0.75, 0.25, 0), etc.
    - Total points = C(4+3-1, 3-1) = C(6, 2) = 15

    References
    ----------
    Das, I., & Dennis, J. E. (1998). Normal-boundary intersection: A new
        method for generating the Pareto surface in nonlinear multicriteria
        optimization problems.
    """

    def generate_recursive(
        dims: int, remaining_weight: float, divisions: int, total_divisions: int
    ) -> List[List[float]]:
        """Recursively generate simplex points with proper normalization."""
        if dims == 1:
            return [[remaining_weight]]

        points = []
        # Use integer divisions to control granularity
        for i in range(divisions + 1):
            weight = (i / total_divisions) if total_divisions > 0 else 0.0
            if weight > remaining_weight + 1e-10:
                break
            new_remaining = remaining_weight - weight
            sub_points = generate_recursive(dims - 1, new_remaining, divisions - i, total_divisions)
            for sub in sub_points:
                points.append([weight] + sub)
        return points

    points = generate_recursive(n_objectives, 1.0, n_divisions, n_divisions)
    return np.array(points)


def generate_two_layer_reference_points(
    n_objectives: int, outer_divisions: int = 4, inner_divisions: int = 2
) -> np.ndarray:
    """
    Generate two-layer reference points for many-objective optimization.

    For problems with many objectives (5+), a single layer of reference
    points may be too sparse. Two-layer reference points provide better
    coverage by combining:
    - Outer layer: Points on the boundary of the simplex
    - Inner layer: Points shifted toward the interior

    Parameters
    ----------
    n_objectives : int
        Number of objectives
    outer_divisions : int, default=4
        Divisions for outer (boundary) layer
    inner_divisions : int, default=2
        Divisions for inner (interior) layer

    Returns
    -------
    reference_points : np.ndarray
        Combined reference points from both layers
    """
    # Generate outer layer
    outer_points = generate_reference_points(n_objectives, outer_divisions)

    # Generate inner layer (scaled and shifted)
    inner_points = generate_reference_points(n_objectives, inner_divisions)

    # Shift inner points toward center
    center = np.ones(n_objectives) / n_objectives
    inner_points = inner_points * 0.5 + center * 0.5

    # Combine layers
    return np.vstack([outer_points, inner_points])


@dataclass
class NSGA3Config:
    """
    Configuration for NSGA-III parameters.

    NSGA-III is designed for many-objective optimization (3+ objectives)
    and uses reference points instead of crowding distance.

    Parameters
    ----------
    population_size : int, default=100
        Population size. Should be close to number of reference points
        for best results.
    generations : int, default=100
        Maximum number of generations.
    mutation_rate : float, default=0.1
        Probability of bit-flip mutation per gene.
    crossover_rate : float, default=0.9
        Probability of crossover.
    n_reference_divisions : int, default=12
        Number of divisions for reference point generation.
        Total points ≈ C(H+M-1, M-1) where H=divisions, M=objectives.
    use_two_layer : bool, default=False
        Use two-layer reference points for many objectives (5+).
    min_features : int, default=1
        Minimum features to select.
    max_features : int, optional
        Maximum features to select.
    random_state : int, optional
        Random seed for reproducibility.
    verbose : bool, default=False
        Print progress during evolution.
    """

    population_size: int = 100
    generations: int = 100
    mutation_rate: float = 0.1
    crossover_rate: float = 0.9
    n_reference_divisions: int = 12
    use_two_layer: bool = False
    min_features: int = 1
    max_features: Optional[int] = None
    random_state: Optional[int] = None
    verbose: bool = False

    def __post_init__(self):
        """Validate configuration."""
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4")
        if self.generations < 1:
            raise ValueError("generations must be >= 1")
        if not (0 <= self.mutation_rate <= 1):
            raise ValueError("mutation_rate must be in [0, 1]")
        if not (0 <= self.crossover_rate <= 1):
            raise ValueError("crossover_rate must be in [0, 1]")
        if self.n_reference_divisions < 1:
            raise ValueError("n_reference_divisions must be >= 1")
        if self.min_features < 1:
            raise ValueError("min_features must be >= 1")
        if self.max_features is not None:
            if self.max_features < self.min_features:
                raise ValueError("max_features must be >= min_features")


class NSGAIII:
    """
    NSGA-III for many-objective optimization.

    NSGA-III (Non-dominated Sorting Genetic Algorithm III) is designed
    for problems with 3 or more objectives. It uses reference points
    instead of crowding distance to maintain diversity, which scales
    better to high-dimensional objective spaces.

    Key differences from NSGA-II:
    1. Uses structured reference points (Das-Dennis method)
    2. Niching-based selection instead of crowding distance
    3. Better scalability to many objectives (5+)

    Parameters
    ----------
    n_features : int
        Number of features (chromosome length)
    objective_functions : List[Callable[[np.ndarray], float]]
        List of objective functions (minimization)
    config : NSGA3Config, optional
        Configuration parameters

    Attributes
    ----------
    population_ : np.ndarray
        Current population
    objective_values_ : np.ndarray
        Objective values for population
    reference_points_ : np.ndarray
        Reference points for niching
    pareto_front_ : List[int]
        Indices of Pareto front solutions
    n_generations_ : int
        Number of generations completed

    Examples
    --------
    >>> def obj1(chrom): return np.sum(chrom)  # Minimize features
    >>> def obj2(chrom): return -np.sum(chrom[:5])  # Maximize first 5
    >>> def obj3(chrom): return abs(5 - np.sum(chrom))  # Target 5 features
    >>>
    >>> nsga3 = NSGAIII(
    ...     n_features=20,
    ...     objective_functions=[obj1, obj2, obj3],
    ...     config=NSGA3Config(generations=100, n_reference_divisions=12)
    ... )
    >>> pareto_pop, pareto_obj, _ = nsga3.evolve()

    References
    ----------
    Deb, K., & Jain, H. (2014). An evolutionary many-objective optimization
        algorithm using reference-point-based nondominated sorting approach,
        part I: Solving problems with box constraints.
    """

    def __init__(
        self,
        n_features: int,
        objective_functions: List[Callable[[np.ndarray], float]],
        config: Optional[NSGA3Config] = None,
    ):
        self.n_features = n_features
        self.objective_functions = objective_functions
        self.n_objectives = len(objective_functions)
        self.config = config if config is not None else NSGA3Config()

        if self.n_objectives < 2:
            raise ValueError("NSGA-III requires at least 2 objective functions")

        # Use isolated Generator instead of global seed
        if self.config.random_state is not None:
            self._rng = np.random.default_rng(self.config.random_state)
        else:
            self._rng = np.random.default_rng()

        # Generate reference points with adaptive divisions for many objectives
        n_divisions = self.config.n_reference_divisions
        if self.n_objectives > 3:
            n_divisions = _adaptive_divisions(
                self.n_objectives, n_divisions, self.config.population_size
            )

        if self.config.use_two_layer:
            self.reference_points_ = generate_two_layer_reference_points(
                self.n_objectives,
                outer_divisions=n_divisions,
                inner_divisions=max(1, n_divisions // 2),
            )
        else:
            self.reference_points_ = generate_reference_points(self.n_objectives, n_divisions)

        # State attributes
        self.population_: Optional[np.ndarray] = None
        self.objective_values_: Optional[np.ndarray] = None
        self.pareto_front_: List[int] = []
        self.n_generations_: int = 0
        self.ideal_point_: Optional[np.ndarray] = None

    def initialize_population(self) -> np.ndarray:
        """Initialize random population with constraints."""
        population = self._rng.integers(
            0, 2, size=(self.config.population_size, self.n_features), dtype=np.uint8
        )

        for i in range(len(population)):
            n_selected = np.sum(population[i])

            # Enforce min_features
            if n_selected < self.config.min_features:
                unselected = np.where(population[i] == 0)[0]
                n_add = self.config.min_features - int(n_selected)
                if len(unselected) >= n_add:
                    add_idx = self._rng.choice(unselected, size=n_add, replace=False)
                    population[i, add_idx] = 1

            # Enforce max_features
            if self.config.max_features is not None:
                n_selected = np.sum(population[i])
                if n_selected > self.config.max_features:
                    selected = np.where(population[i] == 1)[0]
                    n_remove = int(n_selected - self.config.max_features)
                    if len(selected) >= n_remove:
                        remove_idx = self._rng.choice(selected, size=n_remove, replace=False)
                        population[i, remove_idx] = 0

        return population

    def evaluate_population(self, population: np.ndarray) -> np.ndarray:
        """Evaluate all objectives for each chromosome."""
        objectives = np.zeros((len(population), self.n_objectives))
        for i, chromosome in enumerate(population):
            for j, obj_fn in enumerate(self.objective_functions):
                objectives[i, j] = obj_fn(chromosome)
        return objectives

    def dominates(self, obj_a: np.ndarray, obj_b: np.ndarray) -> bool:
        """Check if solution A dominates solution B (Pareto dominance)."""
        return np.all(obj_a <= obj_b) and np.any(obj_a < obj_b)

    def fast_non_dominated_sort(
        self, objective_values: np.ndarray
    ) -> Tuple[List[List[int]], np.ndarray]:
        """Fast non-dominated sorting (same as NSGA-II)."""
        n_solutions = len(objective_values)
        domination_counts = np.zeros(n_solutions, dtype=int)
        dominated_solutions = [[] for _ in range(n_solutions)]
        ranks = np.zeros(n_solutions, dtype=int)
        fronts = [[]]

        for i in range(n_solutions):
            for j in range(i + 1, n_solutions):
                if self.dominates(objective_values[i], objective_values[j]):
                    dominated_solutions[i].append(j)
                    domination_counts[j] += 1
                elif self.dominates(objective_values[j], objective_values[i]):
                    dominated_solutions[j].append(i)
                    domination_counts[i] += 1

        for i in range(n_solutions):
            if domination_counts[i] == 0:
                ranks[i] = 0
                fronts[0].append(i)

        current_front = 0
        while fronts[current_front]:
            next_front = []
            for i in fronts[current_front]:
                for j in dominated_solutions[i]:
                    domination_counts[j] -= 1
                    if domination_counts[j] == 0:
                        ranks[j] = current_front + 1
                        next_front.append(j)
            current_front += 1
            if next_front:
                fronts.append(next_front)
            else:
                break

        return fronts, ranks

    def normalize_objectives(self, objective_values: np.ndarray, indices: List[int]) -> np.ndarray:
        """
        Normalize objectives using ideal and nadir points.

        Parameters
        ----------
        objective_values : np.ndarray
            Original objective values
        indices : List[int]
            Indices of solutions to normalize

        Returns
        -------
        normalized : np.ndarray
            Normalized objective values in [0, 1]
        """
        subset = objective_values[indices]

        # Update ideal point (best seen for each objective)
        current_ideal = np.min(subset, axis=0)
        if self.ideal_point_ is None:
            self.ideal_point_ = current_ideal
        else:
            self.ideal_point_ = np.minimum(self.ideal_point_, current_ideal)

        # Calculate nadir point (worst in subset)
        nadir_point = np.max(subset, axis=0)

        # Prevent division by zero
        ranges = nadir_point - self.ideal_point_
        ranges[ranges < 1e-10] = 1.0

        # Normalize
        normalized = (subset - self.ideal_point_) / ranges
        return normalized

    def associate_to_reference_points(
        self, normalized_objectives: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Associate solutions to their nearest reference points.

        Uses perpendicular distance to reference lines.

        Parameters
        ----------
        normalized_objectives : np.ndarray
            Normalized objective values

        Returns
        -------
        associations : np.ndarray
            Index of nearest reference point for each solution
        distances : np.ndarray
            Perpendicular distance to nearest reference point
        """
        n_solutions = len(normalized_objectives)
        associations = np.zeros(n_solutions, dtype=int)
        distances = np.zeros(n_solutions)

        for i, obj in enumerate(normalized_objectives):
            min_dist = np.inf
            min_idx = 0

            for j, ref in enumerate(self.reference_points_):
                # Calculate perpendicular distance to reference line
                # Reference line goes from origin through reference point
                ref_norm = np.linalg.norm(ref)
                if ref_norm < 1e-10:
                    continue

                # Project solution onto reference line
                projection_length = np.dot(obj, ref) / ref_norm
                projection = ref * projection_length / ref_norm

                # Perpendicular distance
                dist = np.linalg.norm(obj - projection)

                if dist < min_dist:
                    min_dist = dist
                    min_idx = j

            associations[i] = min_idx
            distances[i] = min_dist

        return associations, distances

    def niching_selection(
        self,
        population: np.ndarray,
        objectives: np.ndarray,
        fronts: List[List[int]],
        target_size: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Select next generation using niching-based selection.

        Unlike NSGA-II's crowding distance, NSGA-III uses reference
        points to maintain diversity in high-dimensional objective spaces.

        Parameters
        ----------
        population : np.ndarray
            Combined population
        objectives : np.ndarray
            Objective values
        fronts : List[List[int]]
            Non-dominated fronts
        target_size : int
            Target population size

        Returns
        -------
        selected_population : np.ndarray
            Selected individuals
        selected_objectives : np.ndarray
            Objective values of selected individuals
        """
        # Collect indices from fronts until we have enough or need partial front
        selected_indices = []
        last_front_idx = 0

        for front_idx, front in enumerate(fronts):
            if len(selected_indices) + len(front) <= target_size:
                selected_indices.extend(front)
                last_front_idx = front_idx
            else:
                last_front_idx = front_idx
                break

        # If we have exactly target_size, we're done
        if len(selected_indices) == target_size:
            return population[selected_indices], objectives[selected_indices]

        # Need to select from the last (critical) front using niching
        remaining = target_size - len(selected_indices)
        critical_front = fronts[last_front_idx]

        # Get all indices we're considering
        all_indices = selected_indices + critical_front

        # Normalize objectives
        normalized = self.normalize_objectives(objectives, all_indices)

        # Associate to reference points
        associations, distances = self.associate_to_reference_points(normalized)

        # Count niche members for each reference point
        niche_counts = np.zeros(len(self.reference_points_), dtype=int)
        for i, idx in enumerate(selected_indices):
            local_idx = all_indices.index(idx)
            niche_counts[associations[local_idx]] += 1

        # Select from critical front using niching
        critical_mask = [all_indices.index(idx) for idx in critical_front]
        critical_associations = associations[critical_mask]
        critical_distances = distances[critical_mask]

        selected_from_critical = []
        remaining_critical = list(range(len(critical_front)))

        while len(selected_from_critical) < remaining and remaining_critical:
            # Find reference point with minimum niche count
            available_refs = set(critical_associations[remaining_critical])
            min_count = min(niche_counts[list(available_refs)])
            min_refs = [r for r in available_refs if niche_counts[r] == min_count]

            # Randomly select one of the minimum reference points
            ref_idx = self._rng.choice(min_refs)

            # Find solutions associated with this reference point
            candidates = [i for i in remaining_critical if critical_associations[i] == ref_idx]

            if not candidates:
                continue

            if niche_counts[ref_idx] == 0:
                # Select closest to reference line
                best_candidate = min(candidates, key=lambda i: critical_distances[i])
            else:
                # Random selection
                best_candidate = self._rng.choice(candidates)

            selected_from_critical.append(critical_front[best_candidate])
            remaining_critical.remove(best_candidate)
            niche_counts[ref_idx] += 1

        # Combine selected indices
        final_indices = selected_indices + selected_from_critical
        return population[final_indices], objectives[final_indices]

    def crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Simulated binary crossover."""
        if self._rng.random() < self.config.crossover_rate:
            point = self._rng.integers(1, self.n_features)
            child1 = np.concatenate([parent1[:point], parent2[point:]])
            child2 = np.concatenate([parent2[:point], parent1[point:]])
            return child1.astype(np.uint8), child2.astype(np.uint8)
        return parent1.copy(), parent2.copy()

    def mutate(self, chromosome: np.ndarray) -> np.ndarray:
        """Bit-flip mutation with constraints."""
        mutated = chromosome.copy()

        for i in range(len(mutated)):
            if self._rng.random() < self.config.mutation_rate:
                mutated[i] = 1 - mutated[i]

        n_selected = np.sum(mutated)

        # Enforce min_features
        if n_selected < self.config.min_features:
            unselected = np.where(mutated == 0)[0]
            n_add = self.config.min_features - int(n_selected)
            if len(unselected) >= n_add:
                add_idx = self._rng.choice(unselected, size=n_add, replace=False)
                mutated[add_idx] = 1

        # Enforce max_features
        if self.config.max_features is not None:
            n_selected = np.sum(mutated)
            if n_selected > self.config.max_features:
                selected = np.where(mutated == 1)[0]
                n_remove = int(n_selected - self.config.max_features)
                if len(selected) >= n_remove:
                    remove_idx = self._rng.choice(selected, size=n_remove, replace=False)
                    mutated[remove_idx] = 0

        return mutated

    def create_offspring(self, population: np.ndarray, fronts: List[List[int]]) -> np.ndarray:
        """Create offspring using tournament selection."""
        offspring = []
        n_needed = len(population)

        # Calculate ranks for tournament
        ranks = np.zeros(len(population), dtype=int)
        for rank, front in enumerate(fronts):
            for idx in front:
                ranks[idx] = rank

        while len(offspring) < n_needed:
            # Tournament selection
            candidates = self._rng.choice(len(population), size=4, replace=False)
            parent1_idx = candidates[np.argmin(ranks[candidates[:2]])]
            parent2_idx = candidates[2 + np.argmin(ranks[candidates[2:]])]

            parent1 = population[parent1_idx]
            parent2 = population[parent2_idx]

            child1, child2 = self.crossover(parent1, parent2)
            child1 = self.mutate(child1)
            child2 = self.mutate(child2)

            offspring.append(child1)
            if len(offspring) < n_needed:
                offspring.append(child2)

        return np.array(offspring[:n_needed], dtype=np.uint8)

    def evolve(self) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        """
        Run NSGA-III evolution.

        Returns
        -------
        pareto_population : np.ndarray
            Solutions in final Pareto front
        pareto_objectives : np.ndarray
            Objective values for Pareto front
        pareto_indices : List[int]
            Indices in final population
        """
        # Initialize
        self.population_ = self.initialize_population()
        self.objective_values_ = self.evaluate_population(self.population_)

        if self.config.verbose:
            print(
                f"NSGA-III: {self.n_objectives} objectives, "
                f"{len(self.reference_points_)} reference points"
            )

        # Evolution loop
        for generation in range(self.config.generations):
            self.n_generations_ = generation + 1

            # Non-dominated sorting
            fronts, _ = self.fast_non_dominated_sort(self.objective_values_)

            # Create offspring
            offspring = self.create_offspring(self.population_, fronts)
            offspring_objectives = self.evaluate_population(offspring)

            # Combine populations
            combined = np.vstack([self.population_, offspring])
            combined_obj = np.vstack([self.objective_values_, offspring_objectives])

            # Non-dominated sorting on combined population
            combined_fronts, _ = self.fast_non_dominated_sort(combined_obj)

            # Niching selection
            self.population_, self.objective_values_ = self.niching_selection(
                combined, combined_obj, combined_fronts, self.config.population_size
            )

            if self.config.verbose and generation % 10 == 0:
                fronts, _ = self.fast_non_dominated_sort(self.objective_values_)
                print(f"Gen {generation}: Pareto front size = {len(fronts[0])}")

        # Final sorting
        fronts, _ = self.fast_non_dominated_sort(self.objective_values_)
        self.pareto_front_ = fronts[0]

        pareto_pop = self.population_[self.pareto_front_]
        pareto_obj = self.objective_values_[self.pareto_front_]

        if self.config.verbose:
            print(f"Final Pareto front: {len(self.pareto_front_)} solutions")

        return pareto_pop, pareto_obj, self.pareto_front_

    def get_statistics(self) -> Dict[str, Any]:
        """
        Get evolution statistics.

        Returns
        -------
        stats : Dict[str, Any]
            Statistics including reference points, ideal point, etc.
        """
        return {
            "n_objectives": self.n_objectives,
            "n_reference_points": len(self.reference_points_),
            "n_generations": self.n_generations_,
            "pareto_front_size": len(self.pareto_front_),
            "ideal_point": self.ideal_point_.tolist() if self.ideal_point_ is not None else None,
            "population_size": self.config.population_size,
        }
