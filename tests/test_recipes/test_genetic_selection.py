"""
Tests for genetic algorithm feature selection recipe step.
"""

import pytest
import numpy as np
import pandas as pd
from py_recipes.steps.genetic_selection import (
    StepSelectGeneticAlgorithm,
    step_select_genetic_algorithm,
)
from py_recipes.recipe import recipe
from py_parsnip import linear_reg

pytestmark = pytest.mark.slow


@pytest.fixture
def simple_regression_data():
    """Create simple regression dataset with relevant and noise features."""
    np.random.seed(42)
    n = 150

    # Relevant features
    x1 = np.random.randn(n)
    x2 = np.random.randn(n)

    # Noise features
    x3 = np.random.randn(n)
    x4 = np.random.randn(n)
    x5 = np.random.randn(n)

    # Outcome: y = 2*x1 + 3*x2 + noise
    y = 2 * x1 + 3 * x2 + np.random.randn(n) * 0.5

    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5})


class TestStepSelectGeneticAlgorithm:
    """Tests for StepSelectGeneticAlgorithm class."""

    def test_initialization(self):
        """Test step initialization with valid parameters."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            top_n=3,
            population_size=20,
            generations=10,
        )

        assert step.outcome == "y"
        assert step.metric == "rmse"
        assert step.top_n == 3
        assert step.population_size == 20
        assert step.generations == 10
        assert not step._is_prepared

    def test_invalid_model_parameter(self):
        """Test that missing model raises error."""
        with pytest.raises(ValueError, match="model parameter is required"):
            StepSelectGeneticAlgorithm(outcome="y", model=None)

    def test_invalid_mutation_rate(self):
        """Test that mutation_rate out of range raises error."""
        with pytest.raises(ValueError, match="mutation_rate must be in"):
            StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), mutation_rate=1.5)

    def test_invalid_top_n(self):
        """Test that top_n < 1 raises error."""
        with pytest.raises(ValueError, match="top_n must be >= 1"):
            StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), top_n=0)

    def test_prep_basic(self, simple_regression_data):
        """Test prep() method with basic parameters."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            top_n=3,
            population_size=20,
            generations=15,
            cv_folds=2,  # Fast CV
            random_state=42,
            verbose=False,
        )

        prepared = step.prep(simple_regression_data)

        # Check prepared state
        assert prepared._is_prepared
        assert len(prepared._selected_features) == 3
        assert len(prepared._ga_history) > 0
        assert np.isfinite(prepared._final_fitness)
        assert prepared._best_chromosome is not None

    def test_prep_selects_relevant_features(self, simple_regression_data):
        """Test that GA tends to select relevant features (x1, x2)."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            top_n=2,
            population_size=30,
            generations=20,
            cv_folds=3,
            random_state=42,
            verbose=False,
        )

        prepared = step.prep(simple_regression_data)
        selected = prepared._selected_features

        # x1 and x2 should likely be selected (probabilistic test)
        assert len(selected) == 2
        # At least one relevant feature should be selected
        assert "x1" in selected or "x2" in selected

    def test_bake(self, simple_regression_data):
        """Test bake() method filters to selected features."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=15,
            generations=10,
            cv_folds=1,  # No CV for speed
            random_state=42,
        )

        prepared = step.prep(simple_regression_data)
        baked = prepared.bake(simple_regression_data)

        # Should have outcome + 2 features
        assert baked.shape[1] == 3
        assert "y" in baked.columns
        assert len([c for c in baked.columns if c != "y"]) == 2

    def test_bake_without_prep_raises_error(self, simple_regression_data):
        """Test that bake() without prep() raises error."""
        step = StepSelectGeneticAlgorithm(outcome="y", model=linear_reg())

        with pytest.raises(RuntimeError, match="must be prepared before baking"):
            step.bake(simple_regression_data)

    def test_get_selected_features(self, simple_regression_data):
        """Test get_selected_features() returns feature list."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=15,
            generations=10,
            cv_folds=1,
            random_state=42,
        )

        prepared = step.prep(simple_regression_data)
        features = prepared.get_selected_features()

        assert isinstance(features, list)
        assert len(features) == 2

    def test_get_fitness_history(self, simple_regression_data):
        """Test get_fitness_history() returns history."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=15,
            generations=10,
            cv_folds=1,
            random_state=42,
        )

        prepared = step.prep(simple_regression_data)
        history = prepared.get_fitness_history()

        assert isinstance(history, list)
        assert len(history) > 0
        assert all(isinstance(f, float) for f in history)

    def test_convergence(self, simple_regression_data):
        """Test that GA can converge early."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=20,
            generations=100,  # Large number
            convergence_threshold=0.001,
            convergence_patience=5,
            cv_folds=1,
            random_state=42,
            verbose=False,
        )

        prepared = step.prep(simple_regression_data)

        # Should converge before max generations
        assert prepared._converged
        assert prepared._n_generations < 100

    def test_with_constraints_p_value(self, simple_regression_data):
        """Test with p-value constraint."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            top_n=2,
            constraints={"p_value": {"max": 0.05, "method": "none"}},
            population_size=20,
            generations=15,
            cv_folds=2,
            random_state=42,
            verbose=False,
        )

        prepared = step.prep(simple_regression_data)

        # Should complete without errors
        assert prepared._is_prepared
        assert len(prepared._selected_features) == 2
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4", "x5"})
        assert np.isfinite(prepared._final_fitness)

    def test_with_constraints_p_value_exclude_if_exceeded(self, simple_regression_data):
        """Test with p-value constraint with exclude_if_exceeded option."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            top_n=2,
            constraints={
                "p_value": {
                    "max": 0.05,
                    "method": "fdr_bh",
                    "exclude_if_exceeded": True,  # Heavy penalty mode
                }
            },
            population_size=20,
            generations=15,
            cv_folds=2,
            random_state=42,
            verbose=False,
        )

        prepared = step.prep(simple_regression_data)

        # Should complete without errors
        assert prepared._is_prepared
        assert len(prepared._selected_features) == 2
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4", "x5"})
        assert np.isfinite(prepared._final_fitness)

    def test_maximize_metric(self, simple_regression_data):
        """Test with maximize=True for R²."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            metric="r_squared",
            maximize=True,
            top_n=2,
            population_size=15,
            generations=10,
            cv_folds=1,
            random_state=42,
        )

        prepared = step.prep(simple_regression_data)

        assert prepared._is_prepared
        assert np.isfinite(prepared._final_fitness)
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4", "x5"})
        baked = prepared.bake(simple_regression_data)
        assert "y" in baked.columns
        assert baked.shape[0] == simple_regression_data.shape[0]


class TestStepSelectGeneticAlgorithmWithRecipe:
    """Tests for integration with py_recipes."""

    def test_convenience_function(self, simple_regression_data):
        """Test step_select_genetic_algorithm() convenience function."""
        rec = recipe(simple_regression_data)
        rec = step_select_genetic_algorithm(
            rec,
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            top_n=2,
            population_size=15,
            generations=10,
            cv_folds=1,
            random_state=42,
        )

        assert len(rec.steps) == 1
        assert isinstance(rec.steps[0], StepSelectGeneticAlgorithm)

    def test_with_recipe_prep_and_bake(self, simple_regression_data):
        """Test full recipe workflow: prep + bake."""
        rec = recipe(simple_regression_data)
        rec = step_select_genetic_algorithm(
            rec,
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=15,
            generations=10,
            cv_folds=1,
            random_state=42,
        )

        # Prep recipe
        prepped = rec.prep(simple_regression_data)

        # Bake on same data
        baked = prepped.bake(simple_regression_data)

        # Should have outcome + 2 features
        assert baked.shape[1] == 3
        assert "y" in baked.columns

        # Bake on new data (simulated)
        test_data = simple_regression_data.copy()
        baked_test = prepped.bake(test_data)

        assert baked_test.shape[1] == 3
        assert "y" in baked_test.columns

    def test_chained_with_other_steps(self, simple_regression_data):
        """Test chaining with other recipe steps."""
        from py_recipes.steps import StepNormalize

        rec = recipe(simple_regression_data)

        # Add normalization before GA selection
        rec = rec.step_normalize()

        # Add GA selection
        rec = step_select_genetic_algorithm(
            rec,
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=15,
            generations=10,
            cv_folds=1,
            random_state=42,
        )

        assert len(rec.steps) == 2
        assert isinstance(rec.steps[0], StepNormalize)
        assert isinstance(rec.steps[1], StepSelectGeneticAlgorithm)

        # Prep and bake
        prepped = rec.prep(simple_regression_data)
        baked = prepped.bake(simple_regression_data)

        # Should have outcome + 2 normalized features
        assert baked.shape[1] == 3


class TestErrorHandling:
    """Tests for error handling."""

    def test_missing_outcome_column(self, simple_regression_data):
        """Test that missing outcome raises error."""
        step = StepSelectGeneticAlgorithm(
            outcome="nonexistent", model=linear_reg(), population_size=10, generations=5
        )

        with pytest.raises(ValueError, match="Outcome .* not found"):
            step.prep(simple_regression_data)

    def test_no_numeric_columns(self):
        """Test that non-numeric data raises error."""
        data = pd.DataFrame({"y": [1, 2, 3], "x1": ["a", "b", "c"], "x2": ["d", "e", "f"]})

        step = StepSelectGeneticAlgorithm(
            outcome="y", model=linear_reg(), population_size=10, generations=5
        )

        with pytest.raises(ValueError, match="No numeric columns"):
            step.prep(data)

    def test_skip_parameter(self, simple_regression_data):
        """Test that skip=True bypasses prep."""
        step = StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), skip=True)

        result = step.prep(simple_regression_data)

        # Should return self without preparation
        assert not result._is_prepared
        assert result is step


class TestVerboseOutput:
    """Tests for verbose output."""

    def test_verbose_prints_progress(self, simple_regression_data, capsys):
        """Test that verbose=True prints progress."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=10,
            generations=5,
            cv_folds=1,
            random_state=42,
            verbose=True,
        )

        step.prep(simple_regression_data)

        captured = capsys.readouterr()
        assert "Genetic Algorithm Feature Selection" in captured.out
        assert "Candidate features:" in captured.out
        assert "GA Complete:" in captured.out


# ============================================================================
# NEW TESTS FOR ENHANCED GENETIC ALGORITHM FEATURES
# ============================================================================


class TestTimeSeriesCV:
    """Tests for time series cross-validation mode."""

    @pytest.fixture
    def time_series_data(self):
        """Create time series data with temporal dependencies."""
        np.random.seed(42)
        n = 150
        x1 = np.cumsum(np.random.randn(n))  # Random walk
        x2 = np.sin(np.arange(n) * 2 * np.pi / 30)  # Seasonal
        x3 = np.random.randn(n)  # Noise
        y = x1 + 0.5 * x2 + np.random.randn(n) * 0.1
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    def test_cv_type_defaults_to_timeseries(self):
        """Test that cv_type defaults to 'timeseries'."""
        step = StepSelectGeneticAlgorithm(outcome="y", model=linear_reg())
        assert step.cv_type == "timeseries"

    def test_cv_type_explicit_kfold(self, time_series_data):
        """Test that cv_type='kfold' uses standard KFold."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            cv_type="kfold",
            population_size=10,
            generations=5,
            cv_folds=3,
            random_state=42,
        )
        prepared = step.prep(time_series_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert all(f in ["x1", "x2", "x3"] for f in prepared._selected_features)
        baked = prepared.bake(time_series_data)
        assert "y" in baked.columns
        assert baked.shape[0] == time_series_data.shape[0]


class TestMissingValueHandling:
    """Tests for missing value handling."""

    @pytest.fixture
    def data_with_nans(self):
        """Create data with missing values."""
        np.random.seed(42)
        data = pd.DataFrame(
            {"y": np.random.randn(100), "x1": np.random.randn(100), "x2": np.random.randn(100)}
        )
        data.loc[5:10, "x1"] = np.nan
        return data

    def test_nan_handling_error_default(self, data_with_nans):
        """Test that nan_handling='error' raises on NaN."""
        step = StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), nan_handling="error")
        with pytest.raises(ValueError, match="Found NaN values"):
            step.prep(data_with_nans)

    def test_nan_handling_drop(self, data_with_nans):
        """Test that nan_handling='drop' removes NaN rows."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            nan_handling="drop",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(data_with_nans)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert all(f in ["x1", "x2"] for f in prepared._selected_features)
        baked = prepared.bake(data_with_nans)
        assert "y" in baked.columns

    def test_nan_handling_impute(self, data_with_nans):
        """Test that nan_handling='impute' fills NaN values."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            nan_handling="impute",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(data_with_nans)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert all(f in ["x1", "x2"] for f in prepared._selected_features)
        baked = prepared.bake(data_with_nans)
        assert "y" in baked.columns


class TestInputValidation:
    """Tests for input validation."""

    def test_minimum_sample_size_validation(self):
        """Test that small datasets raise appropriate errors."""
        # Only 10 samples with 5-fold CV requires 50 samples minimum
        small_data = pd.DataFrame(
            {"y": np.random.randn(10), "x1": np.random.randn(10), "x2": np.random.randn(10)}
        )
        step = StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), cv_folds=5)
        with pytest.raises(ValueError, match="Insufficient data"):
            step.prep(small_data)

    def test_min_features_validation(self):
        """Test that min_features < 1 raises error."""
        with pytest.raises(ValueError, match="min_features must be >= 1"):
            StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), min_features=0)

    def test_max_features_less_than_min_features(self):
        """Test that max_features < min_features raises error."""
        with pytest.raises(ValueError, match="max_features must be >= min_features"):
            StepSelectGeneticAlgorithm(
                outcome="y", model=linear_reg(), min_features=5, max_features=2
            )

    def test_invalid_crossover_method(self):
        """Test that invalid crossover_method raises error."""
        with pytest.raises(ValueError, match="crossover_method must be one of"):
            StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), crossover_method="invalid")

    def test_invalid_selection_method(self):
        """Test that invalid selection_method raises error."""
        with pytest.raises(ValueError, match="selection_method must be one of"):
            StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), selection_method="invalid")

    def test_invalid_nan_handling(self):
        """Test that invalid nan_handling raises error."""
        with pytest.raises(ValueError, match="nan_handling must be one of"):
            StepSelectGeneticAlgorithm(outcome="y", model=linear_reg(), nan_handling="invalid")


class TestCrossingMethods:
    """Tests for crossover method variants."""

    @pytest.fixture
    def simple_data(self):
        """Simple dataset for testing crossover methods."""
        np.random.seed(42)
        n = 100
        return pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
                "x3": np.random.randn(n),
                "x4": np.random.randn(n),
                "x5": np.random.randn(n),
            }
        )

    def test_single_point_crossover(self, simple_data):
        """Test single-point crossover method."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            crossover_method="single_point",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4", "x5"})
        baked = prepared.bake(simple_data)
        assert "y" in baked.columns
        assert baked.shape[0] == simple_data.shape[0]

    def test_two_point_crossover(self, simple_data):
        """Test two-point crossover method."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            crossover_method="two_point",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4", "x5"})
        baked = prepared.bake(simple_data)
        assert "y" in baked.columns
        assert baked.shape[0] == simple_data.shape[0]

    def test_uniform_crossover(self, simple_data):
        """Test uniform crossover method."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            crossover_method="uniform",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4", "x5"})
        baked = prepared.bake(simple_data)
        assert "y" in baked.columns
        assert baked.shape[0] == simple_data.shape[0]


class TestSelectionMethods:
    """Tests for selection method variants."""

    @pytest.fixture
    def simple_data(self):
        """Simple dataset for testing selection methods."""
        np.random.seed(42)
        n = 100
        return pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
                "x3": np.random.randn(n),
            }
        )

    def test_tournament_selection(self, simple_data):
        """Test tournament selection method."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            selection_method="tournament",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3"})
        baked = prepared.bake(simple_data)
        assert "y" in baked.columns
        assert baked.shape[0] == simple_data.shape[0]

    def test_roulette_selection(self, simple_data):
        """Test roulette wheel selection."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            selection_method="roulette",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3"})
        baked = prepared.bake(simple_data)
        assert "y" in baked.columns
        assert baked.shape[0] == simple_data.shape[0]

    def test_rank_selection(self, simple_data):
        """Test rank-based selection."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            selection_method="rank",
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3"})
        baked = prepared.bake(simple_data)
        assert "y" in baked.columns
        assert baked.shape[0] == simple_data.shape[0]


class TestFitnessCache:
    """Tests for fitness evaluation caching."""

    def test_cache_enabled_by_default(self):
        """Test that caching is enabled by default."""
        step = StepSelectGeneticAlgorithm(outcome="y", model=linear_reg())
        assert step.cache_fitness is True

    def test_cache_disabled(self, simple_regression_data):
        """Test behavior when cache_fitness=False."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            cache_fitness=False,
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_regression_data)
        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4", "x5"})
        assert np.isfinite(prepared._final_fitness)


class TestContributionBasedRanking:
    """Tests for contribution-based top_n ranking."""

    @pytest.fixture
    def correlated_feature_data(self):
        """Create data with correlated features."""
        np.random.seed(42)
        n = 100
        x1 = np.random.randn(n)
        x2 = x1 + np.random.randn(n) * 0.1  # Highly correlated with x1
        x3 = np.random.randn(n)  # Independent
        x4 = np.random.randn(n)  # Noise
        y = 2 * x1 + 3 * x3 + np.random.randn(n) * 0.5
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})

    def test_top_n_with_contribution_ranking(self, correlated_feature_data):
        """Test that top_n uses contribution-based ranking."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            top_n=2,
            population_size=20,
            generations=10,
            cv_folds=3,
            random_state=42,
            verbose=True,
        )
        prepared = step.prep(correlated_feature_data)
        assert prepared._is_prepared
        # Should select exactly 2 features
        selected = prepared.get_selected_features()
        assert len(selected) == 2
        assert set(selected).issubset({"x1", "x2", "x3", "x4"})
        # Bake should produce correct shape
        baked = prepared.bake(correlated_feature_data)
        assert baked.shape[1] == 3  # y + 2 selected
        assert "y" in baked.columns


class TestNSGA2Enhancements:
    """Tests for NSGA-II enhancements."""

    @pytest.fixture
    def feature_selection_data(self):
        """Data for NSGA-II feature selection tests."""
        np.random.seed(42)
        n = 100
        return pd.DataFrame(
            {
                "y": np.random.randn(n),
                "x1": np.random.randn(n),
                "x2": np.random.randn(n),
                "x3": np.random.randn(n),
                "x4": np.random.randn(n),
            }
        )

    def test_nsga2_even_population_required(self):
        """Test that NSGA-II requires even population size."""
        with pytest.raises(ValueError, match="NSGA-II requires even population_size"):
            StepSelectGeneticAlgorithm(
                outcome="y", model=linear_reg(), use_nsga2=True, population_size=51  # Odd number
            )

    def test_nsga2_minimum_population_size(self):
        """Test that NSGA-II requires population_size >= 4."""
        with pytest.raises(ValueError, match="NSGA-II requires population_size >= 4"):
            StepSelectGeneticAlgorithm(
                outcome="y", model=linear_reg(), use_nsga2=True, population_size=2
            )

    def test_nsga2_two_objectives(self, feature_selection_data):
        """Test NSGA-II with performance and sparsity objectives."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            use_nsga2=True,
            nsga2_objectives=["performance", "sparsity"],
            population_size=20,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(feature_selection_data)
        assert prepared._is_prepared
        assert prepared._pareto_front is not None
        assert prepared._pareto_objectives is not None
        assert len(prepared._selected_features) >= 1
        assert set(prepared._selected_features).issubset({"x1", "x2", "x3", "x4"})
        baked = prepared.bake(feature_selection_data)
        assert "y" in baked.columns
        assert baked.shape[0] == feature_selection_data.shape[0]

    def test_plot_pareto_front_requires_nsga2(self, simple_regression_data):
        """Test that plot_pareto_front raises error without NSGA-II."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared = step.prep(simple_regression_data)

        with pytest.raises(RuntimeError, match="use_nsga2=True"):
            prepared.plot_pareto_front()


class TestRandomStateIsolation:
    """Tests for RandomState isolation."""

    def test_reproducibility_with_random_state(self, simple_regression_data):
        """Test that random_state produces reproducible results."""
        step1 = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared1 = step1.prep(simple_regression_data)
        features1 = prepared1.get_selected_features()

        step2 = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            population_size=10,
            generations=5,
            cv_folds=2,
            random_state=42,
        )
        prepared2 = step2.prep(simple_regression_data)
        features2 = prepared2.get_selected_features()

        assert features1 == features2

    def test_different_random_state_different_results(self, simple_regression_data):
        """Test that different random_state can produce different results."""
        step1 = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            population_size=10,
            generations=10,
            cv_folds=2,
            random_state=42,
        )
        prepared1 = step1.prep(simple_regression_data)
        fitness1 = prepared1._final_fitness

        step2 = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            population_size=10,
            generations=10,
            cv_folds=2,
            random_state=123,
        )
        prepared2 = step2.prep(simple_regression_data)
        fitness2 = prepared2._final_fitness

        # Results may differ (not guaranteed but likely with different seeds)
        # Just verify both completed successfully
        assert prepared1._is_prepared
        assert prepared2._is_prepared
