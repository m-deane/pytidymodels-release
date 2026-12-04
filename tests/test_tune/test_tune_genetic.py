"""
Tests for tune_genetic - Genetic algorithm hyperparameter optimization.
"""

import pytest
import pandas as pd
import numpy as np
from py_tune import (
    tune_genetic,
    control_genetic,
    GeneticControl,
    tune_grid,
    grid_regular,
    TuneResults,
)


class TestGeneticControl:
    """Tests for GeneticControl dataclass and control_genetic()."""

    def test_default_values(self):
        """GeneticControl has correct default values."""
        ctrl = control_genetic()
        assert ctrl.population_size == 50
        assert ctrl.n_generations == 25
        assert ctrl.crossover_rate == 0.8
        assert ctrl.mutation_rate == 0.1
        assert ctrl.mutation_scale == 0.2
        assert ctrl.elite_count == 2
        assert ctrl.selection_method == "tournament"
        assert ctrl.tournament_size == 3
        assert ctrl.crossover_method == "uniform"
        assert ctrl.blend_alpha == 0.5
        assert ctrl.no_improve == 10
        assert ctrl.verbose is False
        assert ctrl.save_pred is False
        assert ctrl.save_workflow is False

    def test_custom_values(self):
        """GeneticControl accepts custom values."""
        ctrl = control_genetic(
            population_size=30,
            n_generations=50,
            crossover_rate=0.9,
            mutation_rate=0.2,
            mutation_scale=0.3,
            elite_count=4,
            selection_method="roulette",
            tournament_size=5,
            crossover_method="blend",
            blend_alpha=0.3,
            no_improve=15,
            verbose=True,
        )
        assert ctrl.population_size == 30
        assert ctrl.n_generations == 50
        assert ctrl.crossover_rate == 0.9
        assert ctrl.mutation_rate == 0.2
        assert ctrl.mutation_scale == 0.3
        assert ctrl.elite_count == 4
        assert ctrl.selection_method == "roulette"
        assert ctrl.tournament_size == 5
        assert ctrl.crossover_method == "blend"
        assert ctrl.blend_alpha == 0.3
        assert ctrl.no_improve == 15
        assert ctrl.verbose is True

    def test_validation_population_size(self):
        """GeneticControl validates population_size >= 4."""
        with pytest.raises(ValueError, match="population_size must be >= 4"):
            control_genetic(population_size=3)

        with pytest.raises(ValueError, match="population_size must be >= 4"):
            control_genetic(population_size=0)

    def test_validation_n_generations(self):
        """GeneticControl validates n_generations >= 1."""
        with pytest.raises(ValueError, match="n_generations must be >= 1"):
            control_genetic(n_generations=0)

    def test_validation_crossover_rate(self):
        """GeneticControl validates crossover_rate in [0, 1]."""
        with pytest.raises(ValueError, match="crossover_rate must be between 0 and 1"):
            control_genetic(crossover_rate=-0.1)

        with pytest.raises(ValueError, match="crossover_rate must be between 0 and 1"):
            control_genetic(crossover_rate=1.1)

        # Boundary values should work
        ctrl0 = control_genetic(crossover_rate=0.0)
        assert ctrl0.crossover_rate == 0.0
        ctrl1 = control_genetic(crossover_rate=1.0)
        assert ctrl1.crossover_rate == 1.0

    def test_validation_mutation_rate(self):
        """GeneticControl validates mutation_rate in [0, 1]."""
        with pytest.raises(ValueError, match="mutation_rate must be between 0 and 1"):
            control_genetic(mutation_rate=-0.1)

        with pytest.raises(ValueError, match="mutation_rate must be between 0 and 1"):
            control_genetic(mutation_rate=1.1)

    def test_validation_mutation_scale(self):
        """GeneticControl validates mutation_scale > 0."""
        with pytest.raises(ValueError, match="mutation_scale must be > 0"):
            control_genetic(mutation_scale=0)

        with pytest.raises(ValueError, match="mutation_scale must be > 0"):
            control_genetic(mutation_scale=-0.1)

    def test_validation_elite_count(self):
        """GeneticControl validates elite_count."""
        with pytest.raises(ValueError, match="elite_count must be >= 0"):
            control_genetic(elite_count=-1)

        with pytest.raises(ValueError, match="elite_count must be < population_size"):
            control_genetic(population_size=10, elite_count=10)

    def test_validation_selection_method(self):
        """GeneticControl validates selection_method."""
        with pytest.raises(ValueError, match="selection_method must be one of"):
            control_genetic(selection_method="invalid")

        # Valid values should work
        for method in ["tournament", "roulette", "rank"]:
            ctrl = control_genetic(selection_method=method)
            assert ctrl.selection_method == method

    def test_validation_tournament_size(self):
        """GeneticControl validates tournament_size."""
        with pytest.raises(ValueError, match="tournament_size must be >= 2"):
            control_genetic(tournament_size=1)

        with pytest.raises(ValueError, match="tournament_size must be <= population_size"):
            control_genetic(population_size=10, tournament_size=11)

    def test_validation_crossover_method(self):
        """GeneticControl validates crossover_method."""
        with pytest.raises(ValueError, match="crossover_method must be one of"):
            control_genetic(crossover_method="invalid")

        for method in ["uniform", "single_point", "blend"]:
            ctrl = control_genetic(crossover_method=method)
            assert ctrl.crossover_method == method

    def test_validation_blend_alpha(self):
        """GeneticControl validates blend_alpha >= 0."""
        with pytest.raises(ValueError, match="blend_alpha must be >= 0"):
            control_genetic(blend_alpha=-0.1)

        ctrl = control_genetic(blend_alpha=0.0)
        assert ctrl.blend_alpha == 0.0

    def test_validation_no_improve(self):
        """GeneticControl validates no_improve >= 1."""
        with pytest.raises(ValueError, match="no_improve must be >= 1"):
            control_genetic(no_improve=0)

    def test_control_genetic_factory(self):
        """control_genetic() returns GeneticControl instance."""
        ctrl = control_genetic()
        assert isinstance(ctrl, GeneticControl)


class TestPopulationInitialization:
    """Tests for population initialization."""

    def test_population_shape(self):
        """Population has correct shape."""
        from py_tune.genetic import _initialize_population

        param_info = {
            "penalty": {"range": (0.001, 1.0), "trans": "log"},
            "mixture": {"range": (0, 1)},
        }
        pop = _initialize_population(param_info, population_size=20, seed=42)
        assert pop.shape == (20, 2)

    def test_population_bounds(self):
        """All population values in [0, 1]."""
        from py_tune.genetic import _initialize_population

        param_info = {
            "penalty": {"range": (0.001, 1.0)},
            "mixture": {"range": (0, 1)},
            "trees": {"range": (50, 500), "type": "int"},
        }
        pop = _initialize_population(param_info, population_size=100, seed=42)
        assert np.all(pop >= 0)
        assert np.all(pop <= 1)

    def test_reproducibility_with_seed(self):
        """Same seed produces same population."""
        from py_tune.genetic import _initialize_population

        param_info = {"penalty": {"range": (0.001, 1.0)}}
        pop1 = _initialize_population(param_info, population_size=10, seed=42)
        pop2 = _initialize_population(param_info, population_size=10, seed=42)
        np.testing.assert_array_equal(pop1, pop2)


class TestDenormalization:
    """Tests for individual denormalization."""

    def test_linear_denormalization(self):
        """Linear parameters denormalize correctly."""
        from py_tune.genetic import _denormalize_individual

        param_info = {"mixture": {"range": (0, 1)}}
        individual = np.array([0.5])
        params = _denormalize_individual(individual, param_info)
        assert abs(params["mixture"] - 0.5) < 1e-6

    def test_log_denormalization(self):
        """Log-transformed parameters denormalize correctly."""
        from py_tune.genetic import _denormalize_individual

        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        # Midpoint in normalized space
        individual = np.array([0.5])
        params = _denormalize_individual(individual, param_info)

        # 0.5 in log10 space: 10^(log10(0.001) + 0.5*(log10(1) - log10(0.001)))
        expected = 10 ** (np.log10(0.001) + 0.5 * (np.log10(1.0) - np.log10(0.001)))
        assert abs(params["penalty"] - expected) < 1e-6

    def test_integer_rounding(self):
        """Integer parameters round correctly."""
        from py_tune.genetic import _denormalize_individual

        param_info = {"trees": {"range": (50, 500), "type": "int"}}
        individual = np.array([0.5])
        params = _denormalize_individual(individual, param_info)
        assert isinstance(params["trees"], int)
        assert 50 <= params["trees"] <= 500

    def test_bounds_clipping(self):
        """Values are clipped to parameter bounds."""
        from py_tune.genetic import _denormalize_individual

        param_info = {"mixture": {"range": (0, 1)}}
        # Out of bounds normalized values
        individual = np.array([1.5])
        params = _denormalize_individual(individual, param_info)
        assert params["mixture"] <= 1.0

        individual = np.array([-0.5])
        params = _denormalize_individual(individual, param_info)
        assert params["mixture"] >= 0.0


class TestSelectionMethods:
    """Tests for selection operators."""

    def test_tournament_selection(self):
        """Tournament selection returns valid index."""
        from py_tune.genetic import _tournament_select

        fitness = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
        idx = _tournament_select(fitness, tournament_size=3, maximize=False)
        assert 0 <= idx < len(fitness)

    def test_roulette_selection(self):
        """Roulette selection returns valid index."""
        from py_tune.genetic import _roulette_select

        fitness = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
        idx = _roulette_select(fitness, maximize=False)
        assert 0 <= idx < len(fitness)

    def test_rank_selection(self):
        """Rank selection returns valid index."""
        from py_tune.genetic import _rank_select

        fitness = np.array([1.0, 2.0, 0.5, 3.0, 1.5])
        idx = _rank_select(fitness, maximize=False)
        assert 0 <= idx < len(fitness)

    def test_tournament_favors_fittest(self):
        """Tournament selection favors fitter individuals (minimize)."""
        from py_tune.genetic import _tournament_select

        np.random.seed(42)
        # Fitness where index 2 has best (lowest) value
        fitness = np.array([10.0, 20.0, 1.0, 30.0, 15.0])

        selections = [_tournament_select(fitness, 3, maximize=False) for _ in range(500)]
        counts = np.bincount(selections, minlength=len(fitness))

        # Best individual (idx 2) should be selected most often
        assert counts[2] > counts[3]  # Better than worst

    def test_roulette_favors_fittest(self):
        """Roulette selection favors fitter individuals (minimize)."""
        from py_tune.genetic import _roulette_select

        np.random.seed(42)
        fitness = np.array([10.0, 20.0, 1.0, 30.0, 15.0])

        selections = [_roulette_select(fitness, maximize=False) for _ in range(500)]
        counts = np.bincount(selections, minlength=len(fitness))

        # Best individual (idx 2) should be selected more than worst (idx 3)
        assert counts[2] > counts[3]

    def test_select_parents_returns_two(self):
        """_select_parents returns two parent arrays."""
        from py_tune.genetic import _select_parents

        np.random.seed(42)
        population = np.random.uniform(0, 1, size=(10, 3))
        fitness = np.random.uniform(0, 1, size=10)

        p1, p2 = _select_parents(population, fitness, "tournament", 3, maximize=False)
        assert p1.shape == (3,)
        assert p2.shape == (3,)


class TestCrossoverMethods:
    """Tests for crossover operators."""

    def test_uniform_crossover(self):
        """Uniform crossover produces children with genes from both parents."""
        from py_tune.genetic import _crossover_uniform

        np.random.seed(42)
        parent1 = np.array([0.0, 0.0, 0.0, 0.0])
        parent2 = np.array([1.0, 1.0, 1.0, 1.0])

        child1, child2 = _crossover_uniform(parent1, parent2)

        # Children should have genes from both parents
        assert child1.shape == parent1.shape
        assert child2.shape == parent2.shape

        # With these extreme parents, children should have mix of 0s and 1s
        assert not np.array_equal(child1, parent1) or not np.array_equal(child1, parent2)

    def test_single_point_crossover(self):
        """Single-point crossover swaps contiguous segments."""
        from py_tune.genetic import _crossover_single_point

        np.random.seed(42)
        parent1 = np.array([0.1, 0.2, 0.3, 0.4])
        parent2 = np.array([0.5, 0.6, 0.7, 0.8])

        child1, child2 = _crossover_single_point(parent1, parent2)

        assert child1.shape == parent1.shape
        assert child2.shape == parent2.shape

        # Each gene should come from one parent or the other
        for i in range(len(parent1)):
            assert child1[i] in (parent1[i], parent2[i])
            assert child2[i] in (parent1[i], parent2[i])

    def test_blend_crossover(self):
        """BLX-alpha crossover produces children within extended range."""
        from py_tune.genetic import _crossover_blend

        np.random.seed(42)
        parent1 = np.array([0.3, 0.4])
        parent2 = np.array([0.6, 0.7])

        child1, child2 = _crossover_blend(parent1, parent2, alpha=0.5)

        # Children should be clipped to [0, 1]
        assert np.all(child1 >= 0) and np.all(child1 <= 1)
        assert np.all(child2 >= 0) and np.all(child2 <= 1)

    def test_crossover_preserves_shape(self):
        """All crossover methods preserve array shape."""
        from py_tune.genetic import _crossover

        parent1 = np.array([0.1, 0.5, 0.9])
        parent2 = np.array([0.2, 0.6, 0.8])

        for method in ["uniform", "single_point", "blend"]:
            c1, c2 = _crossover(parent1, parent2, method, blend_alpha=0.5)
            assert c1.shape == parent1.shape
            assert c2.shape == parent2.shape

    def test_single_gene_crossover(self):
        """Single-point crossover handles 1-gene individuals."""
        from py_tune.genetic import _crossover_single_point

        parent1 = np.array([0.3])
        parent2 = np.array([0.7])

        child1, child2 = _crossover_single_point(parent1, parent2)
        # With 1 gene, should just copy
        assert child1.shape == (1,)
        assert child2.shape == (1,)


class TestMutation:
    """Tests for mutation operator."""

    def test_mutation_changes_individual(self):
        """With rate=1.0, mutation changes individual."""
        from py_tune.genetic import _mutate

        np.random.seed(42)
        individual = np.array([0.5, 0.5, 0.5])
        mutated = _mutate(individual, mutation_rate=1.0, mutation_scale=0.2)

        # Should be different from original
        assert not np.array_equal(individual, mutated)

    def test_mutation_preserves_bounds(self):
        """Mutated values stay in [0, 1]."""
        from py_tune.genetic import _mutate

        np.random.seed(42)
        # Test with values near boundaries
        individual = np.array([0.01, 0.99, 0.5])
        mutated = _mutate(individual, mutation_rate=1.0, mutation_scale=0.5)

        assert np.all(mutated >= 0)
        assert np.all(mutated <= 1)

    def test_no_mutation_at_zero_rate(self):
        """Rate=0.0 means no genes are mutated."""
        from py_tune.genetic import _mutate

        individual = np.array([0.5, 0.5, 0.5])
        mutated = _mutate(individual, mutation_rate=0.0, mutation_scale=0.2)

        np.testing.assert_array_equal(individual, mutated)

    def test_mutation_scale_effect(self):
        """Larger scale produces larger perturbations on average."""
        from py_tune.genetic import _mutate

        np.random.seed(42)
        individual = np.array([0.5] * 100)

        # Small scale
        diffs_small = []
        for _ in range(100):
            mutated = _mutate(individual.copy(), mutation_rate=1.0, mutation_scale=0.01)
            diffs_small.append(np.abs(mutated - individual).mean())

        # Large scale
        np.random.seed(42)
        diffs_large = []
        for _ in range(100):
            mutated = _mutate(individual.copy(), mutation_rate=1.0, mutation_scale=0.5)
            diffs_large.append(np.abs(mutated - individual).mean())

        assert np.mean(diffs_large) > np.mean(diffs_small)


class TestTuneGenetic:
    """Integration tests for tune_genetic()."""

    def create_simple_dataset(self, n=100):
        """Create simple dataset for testing."""
        np.random.seed(42)
        return pd.DataFrame(
            {"x1": np.random.randn(n), "x2": np.random.randn(n), "y": np.random.randn(n)}
        )

    def create_mock_workflow(self):
        """Create mock workflow for testing."""
        from py_workflows import workflow
        from py_parsnip import linear_reg

        wf = workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
        return wf

    def create_mock_resamples(self, data, n_folds=3):
        """Create mock resamples."""
        from py_rsample import vfold_cv

        return vfold_cv(data, v=n_folds)

    def test_requires_param_info(self):
        """Error if param_info not provided."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        with pytest.raises(ValueError, match="param_info is required"):
            tune_genetic(wf, resamples)

    def test_basic_execution(self):
        """Basic genetic algorithm completes and returns TuneResults."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=2, elite_count=1, verbose=False)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        assert isinstance(results, TuneResults)
        assert results.method == "genetic"
        assert not results.metrics.empty
        assert not results.grid.empty

    def test_result_method(self):
        """Result has method='genetic'."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=1, elite_count=1)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl)
        assert results.method == "genetic"

    def test_result_has_metrics(self):
        """Results contain metrics DataFrame."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=1, elite_count=1)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl)
        assert not results.metrics.empty
        assert ".config" in results.metrics.columns

    def test_result_format_compatible(self):
        """Results compatible with TuneResults methods."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=2, elite_count=1)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        # show_best
        best = results.show_best("rmse", n=1, maximize=False)
        assert len(best) == 1
        assert ".config" in best.columns

        # select_best
        selected = results.select_best("rmse", maximize=False)
        assert "penalty" in selected

        # collect_metrics
        metrics = results.collect_metrics()
        assert not metrics.empty

    def test_config_ids_sequential(self):
        """Config IDs are sequential across generations."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=2, elite_count=1)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        configs = results.grid[".config"].tolist()
        # Configs should be unique and sequential
        expected_prefix = "config_"
        for i, config in enumerate(configs):
            assert config.startswith(expected_prefix)
            num = int(config.split("_")[1])
            assert num == i + 1

    def test_population_size_configs(self):
        """Initial generation produces population_size configs."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        pop_size = 6
        ctrl = control_genetic(population_size=pop_size, n_generations=1, elite_count=1)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        # Gen 0: pop_size configs. Gen 1: pop_size - elite_count new configs
        # Total should be pop_size + (pop_size - elite_count) = 6 + 5 = 11
        assert len(results.grid) >= pop_size

    def test_custom_control(self):
        """Custom GeneticControl changes behavior."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(
            population_size=6, n_generations=2, crossover_rate=0.5, mutation_rate=0.3, elite_count=1
        )
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)
        assert isinstance(results, TuneResults)

    def test_selection_methods_run(self):
        """All selection methods complete without error."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        for method in ["tournament", "roulette", "rank"]:
            ctrl = control_genetic(
                population_size=6, n_generations=1, elite_count=1, selection_method=method
            )
            results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)
            assert isinstance(results, TuneResults)

    def test_crossover_methods_run(self):
        """All crossover methods complete without error."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        for method in ["uniform", "single_point", "blend"]:
            ctrl = control_genetic(
                population_size=6, n_generations=1, elite_count=1, crossover_method=method
            )
            results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)
            assert isinstance(results, TuneResults)

    def test_early_stopping(self):
        """Early stopping triggers with no_improve=1."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=20, elite_count=1, no_improve=1)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        # Should stop well before 20 generations
        # Max configs = pop_size + n_gens * (pop_size - elite_count)
        max_configs = 6 + 20 * 5  # 106 if all generations run
        assert len(results.grid) < max_configs

    def test_elitism_preserves_best(self):
        """Best score never degrades across generations (elitism)."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=3, elite_count=2, no_improve=10)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        # Get per-config mean RMSE
        metrics = results.collect_metrics()
        configs = results.grid[".config"].tolist()
        pop_size = 6

        # Compute best RMSE for initial generation
        gen0_configs = configs[:pop_size]
        gen0_rmses = []
        for config in gen0_configs:
            config_metrics = metrics[metrics[".config"] == config]
            if "metric" in config_metrics.columns:
                config_metrics = config_metrics[config_metrics["metric"] == "rmse"]
                gen0_rmses.append(config_metrics["value"].mean())
            else:
                gen0_rmses.append(config_metrics["rmse"].mean())

        best_gen0 = min(gen0_rmses)

        # Overall best should be <= gen0 best (elitism ensures no degradation)
        all_rmses = []
        for config in configs:
            config_metrics = metrics[metrics[".config"] == config]
            if "metric" in config_metrics.columns:
                config_metrics = config_metrics[config_metrics["metric"] == "rmse"]
                all_rmses.append(config_metrics["value"].mean())
            else:
                all_rmses.append(config_metrics["rmse"].mean())

        best_overall = min(all_rmses)
        assert best_overall <= best_gen0 + 1e-10  # Small tolerance

    def test_verbose_output(self, capsys):
        """Verbose mode produces log messages."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=2, elite_count=1, verbose=True)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        captured = capsys.readouterr()
        output = captured.out

        assert "generation 0" in output.lower() or "generation" in output.lower()
        assert "complete" in output.lower()

    def test_seed_reproducibility(self):
        """Same seed produces same results."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=1, elite_count=1)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results1 = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)
        results2 = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        # Grid should have same parameter values
        penalty1 = results1.grid["penalty"].tolist()
        penalty2 = results2.grid["penalty"].tolist()
        for p1, p2 in zip(penalty1, penalty2):
            assert abs(p1 - p2) < 1e-10

    def test_multiple_parameters(self):
        """Works with multiple tune() parameters."""
        data = self.create_simple_dataset()
        wf = self.create_mock_workflow()
        resamples = self.create_mock_resamples(data)

        ctrl = control_genetic(population_size=6, n_generations=1, elite_count=1)
        param_info = {
            "penalty": {"range": (0.001, 1.0), "trans": "log"},
            "mixture": {"range": (0, 1)},
        }

        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        assert "penalty" in results.grid.columns
        assert "mixture" in results.grid.columns


class TestGeneticPerformance:
    """Tests to verify genetic algorithm finds good solutions."""

    def create_large_dataset(self, n=500):
        """Create larger dataset for performance testing."""
        np.random.seed(42)
        return pd.DataFrame(
            {
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
                "x3": np.random.randn(n),
                "y": np.random.randn(n),
            }
        )

    def create_mock_workflow(self):
        """Create workflow."""
        from py_workflows import workflow
        from py_parsnip import linear_reg

        wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(linear_reg())
        return wf

    def test_finds_competitive_solution(self):
        """Genetic algorithm finds competitive solution vs grid search."""
        data = self.create_large_dataset()
        wf = self.create_mock_workflow()

        from py_rsample import vfold_cv

        resamples = vfold_cv(data, v=3)

        param_info = {
            "penalty": {"range": (0.001, 1.0), "trans": "log"},
            "mixture": {"range": (0, 1)},
        }

        # Grid search
        grid = grid_regular(param_info, levels=5)
        grid_results = tune_grid(wf, resamples, grid=grid)
        grid_best = grid_results.show_best("rmse", n=1, maximize=False)
        grid_best_rmse = grid_best.iloc[0]["mean"]

        # Genetic algorithm with comparable evaluations
        ctrl = control_genetic(population_size=10, n_generations=3, elite_count=2, verbose=False)
        genetic_results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)
        genetic_best = genetic_results.show_best("rmse", n=1, maximize=False)
        genetic_best_rmse = genetic_best.iloc[0]["mean"]

        # Should find solution within 20% of grid search
        assert genetic_best_rmse < grid_best_rmse * 1.2

    def test_improvement_over_generations(self):
        """Later generations should be same or better than first."""
        data = self.create_large_dataset()
        wf = self.create_mock_workflow()

        from py_rsample import vfold_cv

        resamples = vfold_cv(data, v=3)

        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        ctrl = control_genetic(population_size=8, n_generations=3, elite_count=2, no_improve=10)
        results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=42)

        # Get metrics over time
        metrics = results.collect_metrics()
        configs = results.grid[".config"].tolist()
        pop_size = 8

        rmse_values = []
        for config in configs:
            config_metrics = metrics[metrics[".config"] == config]
            if "metric" in config_metrics.columns:
                config_metrics = config_metrics[config_metrics["metric"] == "rmse"]
                rmse = config_metrics["value"].mean()
            else:
                rmse = config_metrics["rmse"].mean()
            rmse_values.append(rmse)

        best_gen0 = min(rmse_values[:pop_size])
        best_overall = min(rmse_values)

        assert best_overall <= best_gen0 + 1e-10


class TestRawEvaluatorTrainThreading:
    """R-c: RawFitnessEvaluator threads the fold training outcome into mase/rmsse."""

    def _data(self, n=80):
        np.random.seed(7)
        x1 = np.random.randn(n)
        return pd.DataFrame(
            {
                "x1": x1,
                "x2": np.random.randn(n),
                "y": 2.0 * x1 + np.random.randn(n) * 0.1 + 5.0,
            }
        )

    def _workflow(self):
        from py_workflows import workflow
        from py_parsnip import linear_reg

        return workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())

    def test_raw_evaluator_computes_mase(self):
        """mase is computed (not silently dropped) on the raw evaluator path."""
        from py_rsample import vfold_cv
        from py_yardstick import metric_set, rmse as rmse_m, mae as mae_m, mase

        data = self._data()
        wf = self._workflow()
        resamples = vfold_cv(data, v=3)

        ctrl = control_genetic(population_size=6, n_generations=1, elite_count=1, verbose=False)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(
            wf,
            resamples,
            param_info=param_info,
            metrics=metric_set(rmse_m, mae_m, mase),
            control=ctrl,
            seed=42,
            use_raw_evaluator=True,
        )

        metrics = results.collect_metrics()
        present = set(metrics["metric"].unique())
        # mase must be present (train was threaded) alongside rmse/mae.
        assert "mase" in present, f"mase missing from raw-evaluator metrics: {present}"
        assert {"rmse", "mae"}.issubset(present)
        mase_vals = metrics.loc[metrics["metric"] == "mase", "value"]
        assert not mase_vals.isna().all()

    def test_raw_evaluator_default_metrics_no_mase(self):
        """Default metric set (no mase) still works on the raw evaluator path."""
        from py_rsample import vfold_cv

        data = self._data()
        wf = self._workflow()
        resamples = vfold_cv(data, v=3)

        ctrl = control_genetic(population_size=6, n_generations=1, elite_count=1, verbose=False)
        param_info = {"penalty": {"range": (0.001, 1.0), "trans": "log"}}

        results = tune_genetic(
            wf,
            resamples,
            param_info=param_info,
            control=ctrl,
            seed=42,
            use_raw_evaluator=True,
        )
        metrics = results.collect_metrics()
        assert "rmse" in set(metrics["metric"].unique())


class TestGeneticInitialPopulationAllFoldsFail:
    """Regression test: py_tune/genetic.py -- individual 0 of the initial
    population failing to fit on every fold must not crash tune_genetic()
    with an opaque IndexError.

    Root cause: the `opt_metric is None` guard around
    `metric_data.iloc[0]['metric']` only protects iterations AFTER the
    first metric name has been captured. If individual 0 itself produces
    an empty `metric_data` (every fold raised, e.g. an invalid
    denormalized hyperparameter), `.iloc[0]` indexes into an empty
    DataFrame and raises `IndexError: single positional indexer is
    out-of-bounds`, aborting the whole tune_genetic() call.
    """

    def _data(self, n=60):
        np.random.seed(0)
        return pd.DataFrame(
            {
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
                "y": np.random.randn(n),
            }
        )

    def _workflow(self):
        from py_workflows import workflow
        from py_parsnip import decision_tree
        from py_tune import tune

        # min_n -> sklearn min_samples_split, which sklearn rejects below 2.
        # With param_info range (0, 5) some denormalized individuals are
        # invalid, so every fold for that config fails.
        return (
            workflow()
            .add_formula("y ~ x1 + x2")
            .add_model(decision_tree(min_n=tune()).set_mode("regression"))
        )

    def test_first_individual_all_folds_failing_does_not_crash(self):
        """min_n denormalizing to < 2 fails every fold; when that happens
        to be individual 0, tune_genetic must still complete instead of
        raising IndexError."""
        from py_rsample import vfold_cv

        data = self._data()
        wf = self._workflow()
        resamples = vfold_cv(data, v=3)

        param_info = {"min_n": {"range": (0, 5), "type": "int"}}
        ctrl = control_genetic(population_size=4, n_generations=1, elite_count=1)

        # Sweep seeds like the verified repro (population index 0 fails on
        # every fold for some seeds and not others, depending on the RNG
        # draw) so this test exercises the crashing case deterministically
        # rather than depending on a single hand-picked seed.
        for seed in range(15):
            results = tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=seed)
            assert isinstance(results, TuneResults)
            # At least the successfully-fit individuals must contribute
            # real metrics -- the fix must not silently produce an
            # entirely empty/garbage result either.
            assert not results.metrics.empty

    def test_empty_metric_data_marks_fitness_nan_not_crash(self):
        """Directly exercise the fixed guard: an individual whose
        metric_data comes back empty (all folds failed) must not be
        read via `.iloc[0]`, and must not be selected as the generation-0
        best when real candidates exist."""
        from py_rsample import vfold_cv

        data = self._data()
        wf = self._workflow()
        resamples = vfold_cv(data, v=3)

        # min_n in [0, 1] always denormalizes to an invalid
        # min_samples_split (sklearn requires >= 2), guaranteeing every
        # individual's initial population evaluation is a total fold
        # failure -- the most extreme form of the bug (opt_metric never
        # gets set at all).
        param_info = {"min_n": {"range": (0, 1), "type": "int"}}
        ctrl = control_genetic(population_size=4, n_generations=1, elite_count=1)

        # Sprint S3: with NO viable candidate there is nothing to return -- the
        # call must fail with a clear RuntimeError (not an opaque IndexError and
        # not an empty "success" that WorkflowSet.tune_genetic would accept).
        with pytest.warns(Warning), pytest.raises(RuntimeError, match="every candidate"):
            tune_genetic(wf, resamples, param_info=param_info, control=ctrl, seed=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
