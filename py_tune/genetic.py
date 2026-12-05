"""
Genetic algorithm for hyperparameter optimization.

Provides tune_genetic() for population-based parameter search using
evolutionary operators: selection, crossover, and mutation.
"""

import numpy as np
import pandas as pd
from typing import Any, Optional, Dict, Callable
from dataclasses import dataclass

from .tune import tune_grid, TuneResults, INT_PARAMS, _compute_fold_metrics
from .racing import _is_maximize_metric


@dataclass
class GeneticControl:
    """
    Control parameters for genetic algorithm optimization.

    Parameters
    ----------
    population_size : int
        Number of individuals per generation (default: 50)
    n_generations : int
        Maximum number of generations (default: 25)
    crossover_rate : float
        Probability of crossover between parents (default: 0.8)
    mutation_rate : float
        Probability of mutation per gene (default: 0.1)
    mutation_scale : float
        Std dev of Gaussian mutation as fraction of [0,1] range (default: 0.2)
    elite_count : int
        Number of elite individuals carried forward unchanged (default: 2)
    selection_method : str
        Parent selection: 'tournament', 'roulette', 'rank' (default: 'tournament')
    tournament_size : int
        Number of individuals in each tournament (default: 3)
    crossover_method : str
        Crossover operator: 'uniform', 'single_point', 'blend' (default: 'uniform')
    blend_alpha : float
        Alpha parameter for BLX-alpha crossover (default: 0.5)
    no_improve : int
        Stop if no improvement after N generations (default: 10)
    verbose : bool
        Print progress messages (default: False)
    save_pred : bool
        Save predictions (default: False)
    save_workflow : bool
        Save workflow (default: False)

    Raises
    ------
    ValueError
        If parameters are invalid
    """

    population_size: int = 50
    n_generations: int = 25
    crossover_rate: float = 0.8
    mutation_rate: float = 0.1
    mutation_scale: float = 0.2
    elite_count: int = 2
    selection_method: str = "tournament"
    tournament_size: int = 3
    crossover_method: str = "uniform"
    blend_alpha: float = 0.5
    no_improve: int = 10
    verbose: bool = False
    save_pred: bool = False
    save_workflow: bool = False

    def __post_init__(self):
        """Validate control parameters."""
        if self.population_size < 4:
            raise ValueError("population_size must be >= 4")

        if self.n_generations < 1:
            raise ValueError("n_generations must be >= 1")

        if not 0 <= self.crossover_rate <= 1:
            raise ValueError("crossover_rate must be between 0 and 1")

        if not 0 <= self.mutation_rate <= 1:
            raise ValueError("mutation_rate must be between 0 and 1")

        if self.mutation_scale <= 0:
            raise ValueError("mutation_scale must be > 0")

        if self.elite_count < 0:
            raise ValueError("elite_count must be >= 0")

        if self.elite_count >= self.population_size:
            raise ValueError("elite_count must be < population_size")

        valid_selections = ["tournament", "roulette", "rank"]
        if self.selection_method not in valid_selections:
            raise ValueError(f"selection_method must be one of {valid_selections}")

        if self.tournament_size < 2:
            raise ValueError("tournament_size must be >= 2")

        if self.tournament_size > self.population_size:
            raise ValueError("tournament_size must be <= population_size")

        valid_crossovers = ["uniform", "single_point", "blend"]
        if self.crossover_method not in valid_crossovers:
            raise ValueError(f"crossover_method must be one of {valid_crossovers}")

        if self.blend_alpha < 0:
            raise ValueError("blend_alpha must be >= 0")

        if self.no_improve < 1:
            raise ValueError("no_improve must be >= 1")


def control_genetic(
    population_size: int = 50,
    n_generations: int = 25,
    crossover_rate: float = 0.8,
    mutation_rate: float = 0.1,
    mutation_scale: float = 0.2,
    elite_count: int = 2,
    selection_method: str = "tournament",
    tournament_size: int = 3,
    crossover_method: str = "uniform",
    blend_alpha: float = 0.5,
    no_improve: int = 10,
    verbose: bool = False,
    save_pred: bool = False,
    save_workflow: bool = False,
) -> GeneticControl:
    """
    Create GeneticControl object with validation.

    Factory function for creating genetic algorithm control parameters.

    Parameters
    ----------
    population_size : int
        Individuals per generation (default: 50)
    n_generations : int
        Maximum generations (default: 25)
    crossover_rate : float
        Crossover probability (default: 0.8)
    mutation_rate : float
        Mutation probability per gene (default: 0.1)
    mutation_scale : float
        Gaussian mutation std dev (default: 0.2)
    elite_count : int
        Elites carried forward (default: 2)
    selection_method : str
        Selection operator (default: 'tournament')
    tournament_size : int
        Tournament size (default: 3)
    crossover_method : str
        Crossover operator (default: 'uniform')
    blend_alpha : float
        BLX-alpha parameter (default: 0.5)
    no_improve : int
        No improvement stopping criterion (default: 10)
    verbose : bool
        Verbose output (default: False)
    save_pred : bool
        Save predictions (default: False)
    save_workflow : bool
        Save workflow (default: False)

    Returns
    -------
    GeneticControl
        Validated control object

    Examples
    --------
    >>> ctrl = control_genetic(population_size=30, n_generations=50)
    >>> ctrl.selection_method
    'tournament'
    """
    return GeneticControl(
        population_size=population_size,
        n_generations=n_generations,
        crossover_rate=crossover_rate,
        mutation_rate=mutation_rate,
        mutation_scale=mutation_scale,
        elite_count=elite_count,
        selection_method=selection_method,
        tournament_size=tournament_size,
        crossover_method=crossover_method,
        blend_alpha=blend_alpha,
        no_improve=no_improve,
        verbose=verbose,
        save_pred=save_pred,
        save_workflow=save_workflow,
    )


def _initialize_population(
    param_info: Dict[str, Dict[str, Any]],
    population_size: int,
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Initialize random population in normalized [0, 1] space.

    Parameters
    ----------
    param_info : Dict[str, Dict[str, Any]]
        Parameter information with ranges
    population_size : int
        Number of individuals
    rng : Optional[np.random.Generator]
        Local numpy Generator for reproducibility. When None a fresh
        default_rng() is used. A Generator is preferred over np.random.seed()
        so GA runs do not mutate global RNG state and are safe across
        loky worker processes.
    seed : Optional[int]
        Backward-compatible seed argument. If provided and ``rng`` is None,
        a fresh ``np.random.default_rng(seed)`` is constructed locally.

    Returns
    -------
    np.ndarray
        Population array of shape (population_size, n_params)
    """
    if rng is None:
        rng = np.random.default_rng(seed)

    n_params = len(param_info)
    return rng.uniform(0, 1, size=(population_size, n_params))


def _denormalize_individual(
    individual: np.ndarray, param_info: Dict[str, Dict[str, Any]]
) -> Dict[str, Any]:
    """
    Denormalize individual from [0, 1] to actual parameter values.

    Parameters
    ----------
    individual : np.ndarray
        Normalized parameter vector
    param_info : Dict[str, Dict[str, Any]]
        Parameter information with ranges

    Returns
    -------
    Dict[str, Any]
        Denormalized parameter values
    """
    params = {}
    param_names = sorted(param_info.keys())

    for i, param_name in enumerate(param_names):
        norm_val = np.clip(individual[i], 0, 1)
        info = param_info[param_name]
        param_range = info.get("range", (0, 1))
        min_val, max_val = param_range
        trans = info.get("trans", "none")

        if trans == "log":
            log_min = np.log10(min_val)
            log_max = np.log10(max_val)
            log_val = log_min + norm_val * (log_max - log_min)
            value = 10**log_val
        else:
            value = min_val + norm_val * (max_val - min_val)

        # Handle integer type (explicit or auto-detected)
        if info.get("type") == "int" or param_name in INT_PARAMS:
            value = int(round(value))

        # Clip to parameter bounds
        value = max(min_val, min(max_val, value))

        params[param_name] = value

    return params


def _tournament_select(
    fitness: np.ndarray,
    tournament_size: int,
    maximize: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """
    Select one parent via tournament selection.

    Parameters
    ----------
    fitness : np.ndarray
        Fitness values for population
    tournament_size : int
        Number of candidates in tournament
    maximize : bool
        Whether higher fitness is better
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    int
        Index of selected individual
    """
    if rng is None:
        rng = np.random.default_rng()

    pop_size = len(fitness)
    candidates = rng.choice(pop_size, size=tournament_size, replace=False)

    if maximize:
        winner = candidates[np.argmax(fitness[candidates])]
    else:
        winner = candidates[np.argmin(fitness[candidates])]

    return winner


def _roulette_select(
    fitness: np.ndarray, maximize: bool = False, rng: Optional[np.random.Generator] = None
) -> int:
    """
    Select one parent via fitness-proportionate (roulette wheel) selection.

    Parameters
    ----------
    fitness : np.ndarray
        Fitness values for population
    maximize : bool
        Whether higher fitness is better
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    int
        Index of selected individual
    """
    if rng is None:
        rng = np.random.default_rng()

    if maximize:
        # Higher is better — shift to make all positive
        shifted = fitness - fitness.min() + 1e-10
    else:
        # Lower is better — invert so lower fitness gets higher probability
        shifted = fitness.max() - fitness + 1e-10

    probabilities = shifted / shifted.sum()
    return rng.choice(len(fitness), p=probabilities)


def _rank_select(
    fitness: np.ndarray, maximize: bool = False, rng: Optional[np.random.Generator] = None
) -> int:
    """
    Select one parent via rank-based selection.

    Parameters
    ----------
    fitness : np.ndarray
        Fitness values for population
    maximize : bool
        Whether higher fitness is better
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    int
        Index of selected individual
    """
    if rng is None:
        rng = np.random.default_rng()

    pop_size = len(fitness)

    if maximize:
        # Higher is better — rank ascending (worst=1, best=N)
        order = np.argsort(fitness)
    else:
        # Lower is better — rank descending (best=N, worst=1)
        order = np.argsort(-fitness)

    ranks = np.empty(pop_size, dtype=float)
    ranks[order] = np.arange(1, pop_size + 1, dtype=float)

    probabilities = ranks / ranks.sum()
    return rng.choice(pop_size, p=probabilities)


def _select_parents(
    population: np.ndarray,
    fitness: np.ndarray,
    method: str,
    tournament_size: int,
    maximize: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> tuple:
    """
    Select two parents using specified selection method.

    Parameters
    ----------
    population : np.ndarray
        Current population
    fitness : np.ndarray
        Fitness values
    method : str
        Selection method
    tournament_size : int
        Tournament size (for tournament selection)
    maximize : bool
        Whether higher fitness is better
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    tuple
        (parent1, parent2) as numpy arrays
    """
    if rng is None:
        rng = np.random.default_rng()

    if method == "tournament":
        idx1 = _tournament_select(fitness, tournament_size, maximize, rng=rng)
        idx2 = _tournament_select(fitness, tournament_size, maximize, rng=rng)
        # Ensure different parents
        attempts = 0
        while idx2 == idx1 and attempts < 10:
            idx2 = _tournament_select(fitness, tournament_size, maximize, rng=rng)
            attempts += 1
    elif method == "roulette":
        idx1 = _roulette_select(fitness, maximize, rng=rng)
        idx2 = _roulette_select(fitness, maximize, rng=rng)
        attempts = 0
        while idx2 == idx1 and attempts < 10:
            idx2 = _roulette_select(fitness, maximize, rng=rng)
            attempts += 1
    elif method == "rank":
        idx1 = _rank_select(fitness, maximize, rng=rng)
        idx2 = _rank_select(fitness, maximize, rng=rng)
        attempts = 0
        while idx2 == idx1 and attempts < 10:
            idx2 = _rank_select(fitness, maximize, rng=rng)
            attempts += 1
    else:
        raise ValueError(f"Unknown selection method: {method}")

    return population[idx1].copy(), population[idx2].copy()


def _crossover_uniform(
    parent1: np.ndarray, parent2: np.ndarray, rng: Optional[np.random.Generator] = None
) -> tuple:
    """
    Uniform crossover — each gene independently chosen from either parent.

    Parameters
    ----------
    parent1 : np.ndarray
        First parent
    parent2 : np.ndarray
        Second parent
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    tuple
        (child1, child2) as numpy arrays
    """
    if rng is None:
        rng = np.random.default_rng()

    mask = rng.random(len(parent1)) < 0.5
    child1 = np.where(mask, parent1, parent2)
    child2 = np.where(mask, parent2, parent1)
    return child1, child2


def _crossover_single_point(
    parent1: np.ndarray, parent2: np.ndarray, rng: Optional[np.random.Generator] = None
) -> tuple:
    """
    Single-point crossover — swap genes after a random point.

    Parameters
    ----------
    parent1 : np.ndarray
        First parent
    parent2 : np.ndarray
        Second parent
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    tuple
        (child1, child2) as numpy arrays
    """
    if rng is None:
        rng = np.random.default_rng()

    n_genes = len(parent1)
    if n_genes <= 1:
        return parent1.copy(), parent2.copy()

    point = rng.integers(1, n_genes)
    child1 = np.concatenate([parent1[:point], parent2[point:]])
    child2 = np.concatenate([parent2[:point], parent1[point:]])
    return child1, child2


def _crossover_blend(
    parent1: np.ndarray,
    parent2: np.ndarray,
    alpha: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> tuple:
    """
    BLX-alpha crossover — children sampled from extended parent range.

    Parameters
    ----------
    parent1 : np.ndarray
        First parent
    parent2 : np.ndarray
        Second parent
    alpha : float
        Extension parameter (default: 0.5)
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    tuple
        (child1, child2) as numpy arrays, clipped to [0, 1]
    """
    if rng is None:
        rng = np.random.default_rng()

    d = np.abs(parent1 - parent2)
    low = np.minimum(parent1, parent2) - alpha * d
    high = np.maximum(parent1, parent2) + alpha * d

    child1 = rng.uniform(low, high)
    child2 = rng.uniform(low, high)

    # Clip to normalized bounds
    child1 = np.clip(child1, 0, 1)
    child2 = np.clip(child2, 0, 1)

    return child1, child2


def _crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    method: str,
    blend_alpha: float = 0.5,
    rng: Optional[np.random.Generator] = None,
) -> tuple:
    """
    Apply crossover using specified method.

    Parameters
    ----------
    parent1 : np.ndarray
        First parent
    parent2 : np.ndarray
        Second parent
    method : str
        Crossover method
    blend_alpha : float
        Alpha for blend crossover
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    tuple
        (child1, child2) as numpy arrays
    """
    if rng is None:
        rng = np.random.default_rng()

    if method == "uniform":
        return _crossover_uniform(parent1, parent2, rng=rng)
    elif method == "single_point":
        return _crossover_single_point(parent1, parent2, rng=rng)
    elif method == "blend":
        return _crossover_blend(parent1, parent2, blend_alpha, rng=rng)
    else:
        raise ValueError(f"Unknown crossover method: {method}")


def _mutate(
    individual: np.ndarray,
    mutation_rate: float,
    mutation_scale: float,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Apply Gaussian mutation to individual.

    Parameters
    ----------
    individual : np.ndarray
        Individual to mutate (in [0, 1] normalized space)
    mutation_rate : float
        Probability of mutation per gene
    mutation_scale : float
        Std dev of Gaussian perturbation
    rng : Optional[np.random.Generator]
        Local numpy Generator (default_rng() if None).

    Returns
    -------
    np.ndarray
        Mutated individual, clipped to [0, 1]
    """
    if rng is None:
        rng = np.random.default_rng()

    mutated = individual.copy()
    mask = rng.random(len(individual)) < mutation_rate

    if mask.any():
        perturbation = rng.normal(0, mutation_scale, size=mask.sum())
        mutated[mask] += perturbation

    return np.clip(mutated, 0, 1)


class _FastFitnessEvaluator:
    """Fast-path fitness evaluator for tune_genetic.

    For workflows with a plain formula preprocessor and a sklearn-compatible
    engine supported by RawFitnessEvaluator's factory registry, this evaluator
    bypasses the full ``tune_grid -> workflow.fit -> mold/forge`` pipeline by
    pre-extracting X/y once and running sklearn fit/predict per fold with
    numpy slicing.

    Only activated when the caller passes ``use_raw_evaluator=True`` to
    ``tune_genetic``. Produces a ``metric_data`` DataFrame with columns
    ``metric``, ``value``, ``.resample``, ``.config`` matching the slow-path
    output exactly so downstream code is unchanged.
    """

    def __init__(self, workflow, resamples, metrics):
        from py_hardhat import mold
        from py_recipes.utils.model_fitness import RawFitnessEvaluator

        preproc = workflow.preprocessor
        if not isinstance(preproc, str):
            raise ValueError(
                "Fast RawFitnessEvaluator path requires a formula preprocessor; "
                f"got {type(preproc).__name__}. Call add_formula(...) not "
                "add_recipe(...) on the workflow, or set use_raw_evaluator=False."
            )
        spec = workflow.spec
        if spec is None:
            raise ValueError(
                "Fast RawFitnessEvaluator path requires a model spec on the "
                "workflow. Call add_model(...) or disable use_raw_evaluator."
            )
        if getattr(spec, "mode", None) == "classification":
            raise ValueError(
                "Fast RawFitnessEvaluator path supports regression only; "
                f"{spec.model_type} is in classification mode. Set "
                "use_raw_evaluator=False to score it through tune_grid."
            )
        factories = RawFitnessEvaluator._get_estimator_factories()
        key = (spec.model_type, spec.engine)
        if key not in factories:
            supported = sorted(factories.keys())
            raise ValueError(
                f"Fast RawFitnessEvaluator path does not support "
                f"model_type={spec.model_type!r}, engine={spec.engine!r}. "
                f"Supported (model_type, engine) pairs: {supported}. "
                "Set use_raw_evaluator=False to fall back to the standard path."
            )
        splits_attr = getattr(resamples, "splits", None)
        if not splits_attr:
            raise ValueError(
                "Fast RawFitnessEvaluator path requires resamples with a "
                ".splits list (e.g. vfold_cv, time_series_cv)."
            )

        # Pre-mold each fold's training and testing frames once up-front.
        # py_rsample CV splits typically reset their sub-DataFrames' indices,
        # so we cannot reliably reconstruct the original frame via concat.
        # Molding per fold keeps the hot fitness loop free of formulaic cost
        # while avoiding the index-reset hazard.
        self._cv_xy = []  # list of (X_train, y_train, X_test, y_test)
        self.feature_names = None
        for sp in splits_attr:
            tr_df = sp.training()
            te_df = sp.testing()
            m_tr = mold(preproc, tr_df)
            m_te = mold(preproc, te_df)
            X_tr_df = m_tr.predictors
            X_te_df = m_te.predictors
            for col in ("Intercept", "(Intercept)"):
                if col in X_tr_df.columns:
                    X_tr_df = X_tr_df.drop(columns=[col])
                if col in X_te_df.columns:
                    X_te_df = X_te_df.drop(columns=[col])
            if self.feature_names is None:
                self.feature_names = list(X_tr_df.columns)
            elif list(X_tr_df.columns) != self.feature_names:
                raise ValueError(
                    "Fast RawFitnessEvaluator path saw inconsistent feature "
                    "columns across CV folds after molding — aborting to "
                    "avoid silent metric corruption."
                )
            self._cv_xy.append(
                (
                    np.ascontiguousarray(X_tr_df.to_numpy(dtype=float)),
                    np.ascontiguousarray(m_tr.outcomes.iloc[:, 0].to_numpy(dtype=float)),
                    np.ascontiguousarray(X_te_df.to_numpy(dtype=float)),
                    np.ascontiguousarray(m_te.outcomes.iloc[:, 0].to_numpy(dtype=float)),
                )
            )

        self.spec = spec
        self._factory = factories[key]
        self._metric_set = metrics  # may be None -> default metric set built lazily
        self._split_labels = [f"Fold{i+1:02d}" for i in range(len(splits_attr))]

    def _default_metric_set(self):
        from py_yardstick import metric_set, rmse, mae, r_squared

        return metric_set(rmse, mae, r_squared)

    def evaluate(self, params: Dict[str, Any], config_id: str) -> pd.DataFrame:
        """Run fit/predict on all CV folds with the given params; return metric DataFrame."""
        from dataclasses import replace as _dc_replace
        from sklearn.base import clone

        merged = dict(self.spec.args) if self.spec.args else {}
        merged.update(params)
        # INT_PARAMS values must be cast (mirror tune_grid behavior)
        for k in list(merged.keys()):
            if k in INT_PARAMS and merged[k] is not None:
                try:
                    merged[k] = int(merged[k])
                except (TypeError, ValueError):
                    pass
        new_spec = _dc_replace(self.spec, args=merged)
        try:
            estimator_template = self._factory(new_spec)
        except Exception as exc:
            # Fall back to slow path on the caller's side by re-raising; the
            # wrapper in tune_genetic converts this into an early exit.
            raise RuntimeError(
                f"Failed to build sklearn estimator for params={params}: {exc}"
            ) from exc

        ms = self._metric_set or self._default_metric_set()
        rows = []
        for (X_train, y_train, X_test, y_test), label in zip(self._cv_xy, self._split_labels):
            est = clone(estimator_template)
            est.fit(X_train, y_train)
            y_pred = est.predict(X_test)
            # Thread the fold's training-outcome series so scale-free TS metrics
            # (mase/rmsse) can compute their naive scaling factor. The fold's
            # y_train is always in scope here; metric_set routes it only to the
            # metrics that declare requires_train, skipping-with-warning otherwise.
            metric_df = _compute_fold_metrics(ms, y_test, y_pred, train=y_train)
            for _, r in metric_df.iterrows():
                rows.append(
                    {
                        "metric": r["metric"],
                        "value": float(r["value"]),
                        ".resample": label,
                        ".config": config_id,
                    }
                )
        return pd.DataFrame(rows, columns=["metric", "value", ".resample", ".config"])


def tune_genetic(
    workflow: Any,
    resamples: Any,
    param_info: Optional[Dict[str, Dict[str, Any]]] = None,
    metrics: Optional[Callable] = None,
    control: Optional[GeneticControl] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = False,
    seed: Optional[int] = None,
    use_raw_evaluator: bool = False,
) -> TuneResults:
    """
    Hyperparameter tuning via genetic algorithm.

    Population-based optimization using evolutionary operators. Maintains a
    population of candidate configurations that evolve over generations through
    selection, crossover, and mutation. Elitism preserves the best solutions.

    Parameters
    ----------
    workflow : Workflow
        Workflow object to tune
    resamples : Any
        Resampling object (e.g., vfold_cv, time_series_cv)
    param_info : Optional[Dict[str, Dict[str, Any]]]
        Parameter information with ranges and transformations
        Example: {'penalty': {'range': (0.001, 1.0), 'trans': 'log'}}
    metrics : Optional[Callable]
        Metric function or metric_set (default: rmse)
    control : Optional[GeneticControl]
        Control parameters (default: GeneticControl())
    n_jobs : Optional[int]
        Number of parallel jobs for CV fold evaluation within each iteration.
        None or 1 for sequential, -1 for all CPU cores.
    verbose : bool
        If True, display progress messages (in addition to control.verbose)
    seed : Optional[int]
        Random seed for reproducibility

    Returns
    -------
    TuneResults
        Results object with method='genetic'
        - metrics: DataFrame with all evaluated configurations
        - grid: DataFrame with parameter values
        - Use show_best(), select_best() to find optimal configuration

    Examples
    --------
    >>> from py_workflows import Workflow
    >>> from py_parsnip import boost_tree
    >>> from py_rsample import vfold_cv
    >>> from py_tune import tune_genetic, control_genetic
    >>>
    >>> wf = Workflow().add_formula("y ~ x1 + x2").add_model(boost_tree())
    >>> folds = vfold_cv(data, v=5)
    >>>
    >>> # Configure genetic algorithm
    >>> ctrl = control_genetic(
    ...     population_size=30,
    ...     n_generations=20,
    ...     selection_method='tournament'
    ... )
    >>>
    >>> # Run optimization
    >>> results = tune_genetic(
    ...     wf, folds,
    ...     param_info={'trees': {'range': (50, 500), 'type': 'int'}},
    ...     control=ctrl
    ... )
    >>>
    >>> # Get best configuration
    >>> best = results.select_best('rmse', maximize=False)
    """
    # L-W1: optional RawFitnessEvaluator-style fast path.
    # When `use_raw_evaluator=True`, skip the `tune_grid -> workflow.fit ->
    # mold/forge` pipeline per candidate and use numpy slicing + sklearn clone
    # against pre-extracted X/y. Supported only when the workflow is
    # formula + sklearn-compatible engine (see `_FastFitnessEvaluator`).
    if control is None:
        control = GeneticControl()

    if param_info is None:
        raise ValueError("param_info is required for genetic algorithm tuning")

    # Local numpy Generator — preferred over np.random.seed() so we don't
    # mutate global RNG state (breaks parallelism across loky workers).
    rng = np.random.default_rng(seed)

    # M-W7: combine the top-level `verbose` flag with `control.verbose` so
    # tune_genetic(wf, folds, verbose=True) prints GA-level progress even
    # when the user didn't set GeneticControl(verbose=True).
    show_progress = verbose or control.verbose

    # Initialize tracking
    all_metrics = []
    all_configs = []
    config_counter = 1

    n_params = len(param_info)
    param_names = sorted(param_info.keys())
    pop_size = control.population_size

    # Initialize population using local rng
    population = _initialize_population(param_info, pop_size, rng=rng)

    # Optional fast-path evaluator
    fast_evaluator = None
    if use_raw_evaluator:
        fast_evaluator = _FastFitnessEvaluator(workflow, resamples, metrics)

    def _evaluate_candidate(params, config_id):
        """Return ``metric_data`` DataFrame (metric, value, .resample, .config)."""
        if fast_evaluator is not None:
            return fast_evaluator.evaluate(params, config_id)
        grid = pd.DataFrame([{**params, ".config": config_id}])
        # raise_on_all_failed=False: a single candidate failing on every fold
        # (e.g. an out-of-domain denormalized hyperparameter) is an expected,
        # gracefully-handled outcome here -- the caller marks its fitness NaN
        # instead of crashing the whole GA run (see the empty-metrics handling
        # immediately below each call site).
        results = tune_grid(
            workflow,
            resamples,
            grid=grid,
            metrics=metrics,
            n_jobs=n_jobs,
            verbose=verbose,
            raise_on_all_failed=False,
        )
        return results.metrics

    # Evaluate initial population
    if show_progress:
        print(f"Generation 0: Evaluating {pop_size} initial individuals")

    fitness = np.zeros(pop_size)
    opt_metric = None

    for i in range(pop_size):
        params = _denormalize_individual(population[i], param_info)
        config_id = f"config_{config_counter:04d}"
        grid = pd.DataFrame([{**params, ".config": config_id}])

        metric_data = _evaluate_candidate(params, config_id)

        all_metrics.append(metric_data)
        all_configs.append(grid)
        config_counter += 1

        # Extract metric value (same pattern as bayes.py)
        if metric_data.empty:
            # Every fold failed to fit this individual's denormalized
            # params (e.g. an invalid hyperparameter value) -- there is
            # no row to read a metric name/value from. Don't touch
            # opt_metric (a later individual may still set it); mark
            # this candidate's fitness NaN so argmax/argmin/argsort
            # below never treat it as the best.
            fitness[i] = np.nan
        elif "metric" in metric_data.columns:
            if opt_metric is None:
                opt_metric = metric_data.iloc[0]["metric"]
            metric_vals = metric_data[metric_data["metric"] == opt_metric]
            fitness[i] = metric_vals["value"].mean()
        else:
            if opt_metric is None:
                opt_metric = [
                    col for col in metric_data.columns if col not in [".config", ".resample"]
                ][0]
            fitness[i] = metric_data[opt_metric].mean()

    # Determine optimization direction from metric metadata.
    # r_squared / accuracy / etc. must be maximized; rmse / mae / etc. minimized.
    maximize = _is_maximize_metric(opt_metric) if opt_metric is not None else False
    if np.all(np.isnan(fitness)):
        # Every individual in the initial population failed to fit on
        # every fold (empty metric_data for all of them, so opt_metric
        # was never set) -- there's no real winner in generation 0.
        # Fall back to individual 0 rather than crash; plain argmax/
        # argmin would do the same thing implicitly but nanargmax/
        # nanargmin raise ValueError on an all-NaN slice.
        best_idx = 0
    elif maximize:
        best_idx = np.nanargmax(fitness)
    else:
        best_idx = np.nanargmin(fitness)

    best_fitness = fitness[best_idx]
    generations_without_improvement = 0

    if show_progress:
        print(f"Generation 0: Best {opt_metric} = {best_fitness:.4f}")

    # Evolution loop
    for gen in range(1, control.n_generations + 1):
        if show_progress:
            print(f"\nGeneration {gen}: Evolving population")

        # Sort population by fitness (best first)
        if maximize:
            sorted_indices = np.argsort(-fitness)
        else:
            sorted_indices = np.argsort(fitness)

        sorted_population = population[sorted_indices]
        sorted_fitness = fitness[sorted_indices]

        # Elitism — carry forward best individuals
        new_population = []
        for e in range(control.elite_count):
            new_population.append(sorted_population[e].copy())

        # Fill remaining population via selection + crossover + mutation
        while len(new_population) < pop_size:
            # Select parents (uses local rng)
            parent1, parent2 = _select_parents(
                population,
                fitness,
                control.selection_method,
                control.tournament_size,
                maximize,
                rng=rng,
            )

            # Crossover
            if rng.random() < control.crossover_rate:
                child1, child2 = _crossover(
                    parent1, parent2, control.crossover_method, control.blend_alpha, rng=rng
                )
            else:
                child1, child2 = parent1.copy(), parent2.copy()

            # Mutation
            child1 = _mutate(child1, control.mutation_rate, control.mutation_scale, rng=rng)
            child2 = _mutate(child2, control.mutation_rate, control.mutation_scale, rng=rng)

            new_population.append(child1)
            if len(new_population) < pop_size:
                new_population.append(child2)

        population = np.array(new_population[:pop_size])

        # Evaluate new population
        # Elites keep their fitness from previous generation
        new_fitness = np.zeros(pop_size)
        for e in range(control.elite_count):
            new_fitness[e] = sorted_fitness[e]

        for i in range(control.elite_count, pop_size):
            params = _denormalize_individual(population[i], param_info)
            config_id = f"config_{config_counter:04d}"
            grid = pd.DataFrame([{**params, ".config": config_id}])

            metric_data = _evaluate_candidate(params, config_id)

            all_metrics.append(metric_data)
            all_configs.append(grid)
            config_counter += 1

            # Extract metric value
            if "metric" in metric_data.columns:
                metric_vals = metric_data[metric_data["metric"] == opt_metric]
                new_fitness[i] = metric_vals["value"].mean()
            else:
                new_fitness[i] = metric_data[opt_metric].mean()

        fitness = new_fitness

        # Check for improvement
        if maximize:
            gen_best = fitness.max()
            improved = gen_best > best_fitness
        else:
            gen_best = fitness.min()
            improved = gen_best < best_fitness

        if improved:
            best_fitness = gen_best
            generations_without_improvement = 0

            if show_progress:
                print(f"Generation {gen}: New best {opt_metric} = {best_fitness:.4f}")
        else:
            generations_without_improvement += 1

            if show_progress:
                print(
                    f"Generation {gen}: Best {opt_metric} = {gen_best:.4f} "
                    f"(no improvement for {generations_without_improvement})"
                )

        # Early stopping
        if generations_without_improvement >= control.no_improve:
            if show_progress:
                print(f"Stopping: No improvement for {control.no_improve} generations")
            break

    if show_progress:
        print(f"\nGenetic algorithm complete: {opt_metric} = {best_fitness:.4f}")
        print(f"Evaluated {config_counter - 1} configurations")

    # Combine all results
    combined_metrics = pd.concat(all_metrics, ignore_index=True)
    if combined_metrics.empty:
        # Every candidate failed on every fold: returning an empty "success"
        # would let WorkflowSet.tune_genetic report the workflow as tuned
        # (errors={}). Mirror tune_bayes/tune_sim_anneal and fail loudly.
        raise RuntimeError(
            "tune_genetic(): every candidate configuration failed to fit on every "
            "resample, so no metrics were produced. Check that param_info names "
            "exactly the model's tunable parameters (a parameter the model lacks, or "
            "an unresolved tune() placeholder, makes every fit fail) and that its "
            "ranges are valid for the engine; see the RuntimeWarning(s) above for "
            "the per-fold fit errors."
        )
    combined_grid = pd.concat(all_configs, ignore_index=True)

    return TuneResults(
        metrics=combined_metrics,
        predictions=pd.DataFrame(),
        workflow=workflow if control.save_workflow else None,
        resamples=resamples,
        grid=combined_grid,
        method="genetic",
    )
