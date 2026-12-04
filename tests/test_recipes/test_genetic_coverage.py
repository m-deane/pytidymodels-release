"""
Coverage gap tests and negative tests for StepSelectGeneticAlgorithm.

Tests high-priority coverage gaps identified during code review:
- Custom callable metric
- cv_type='blocked' with cv_gap
- warm_start with ndarray
- top_n + max_features precedence
- SUS selection method
- columns as callable selector
- Negative/validation tests
"""

import pytest
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error

from py_recipes.recipe import recipe
from py_recipes.steps.genetic_selection import StepSelectGeneticAlgorithm
from py_parsnip import linear_reg

pytestmark = pytest.mark.slow

# ---------------------------------------------------------------------------
# Shared fixture - small synthetic data for speed
# ---------------------------------------------------------------------------


@pytest.fixture
def small_data():
    """Small regression dataset: 50 rows, 5 features. Fast for GA tests."""
    rng = np.random.default_rng(42)
    n = 50
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    x4 = rng.standard_normal(n)
    x5 = rng.standard_normal(n)
    y = 3.0 * x1 + 2.0 * x2 + rng.standard_normal(n) * 0.5
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5})


# Minimal GA settings for fast tests
FAST_GA = dict(
    population_size=8,
    generations=3,
    cv_folds=2,
    cv_type="kfold",
    random_state=42,
    verbose=False,
)


# ===========================================================================
# High-Priority Coverage Gap Tests
# ===========================================================================


class TestCustomCallableMetric:
    """Verify metric=callable works (lambda y_true, y_pred -> float)."""

    def test_custom_callable_metric(self, small_data):
        custom_metric = lambda y_true, y_pred: mean_squared_error(y_true, y_pred) ** 0.5
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            metric=custom_metric,
            maximize=False,
            **FAST_GA,
        )
        prepared = step.prep(small_data)

        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert all(f in ["x1", "x2", "x3", "x4", "x5"] for f in prepared._selected_features)

        baked = prepared.bake(small_data)
        predictor_cols = [c for c in baked.columns if c != "y"]
        assert len(predictor_cols) >= 1
        assert "y" in baked.columns


class TestCVTypeBlocked:
    """Verify cv_type='blocked' with cv_gap works."""

    def test_cv_type_blocked_with_gap(self, small_data):
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            cv_type="blocked",
            cv_gap=2,
            **{k: v for k, v in FAST_GA.items() if k != "cv_type"},
        )
        prepared = step.prep(small_data)

        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        assert all(f in ["x1", "x2", "x3", "x4", "x5"] for f in prepared._selected_features)

    def test_cv_type_blocked_without_gap(self, small_data):
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            cv_type="blocked",
            cv_gap=0,
            **{k: v for k, v in FAST_GA.items() if k != "cv_type"},
        )
        prepared = step.prep(small_data)
        assert prepared._is_prepared


class TestWarmStartNdarray:
    """Verify warm_start with ndarray works."""

    def test_warm_start_ndarray(self, small_data):
        # 5 features -> chromosomes of length 5
        initial_pop = np.array(
            [
                [1, 1, 0, 0, 0],
                [0, 0, 1, 1, 1],
            ],
            dtype=np.uint8,
        )

        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            warm_start=initial_pop,
            **FAST_GA,
        )
        prepared = step.prep(small_data)

        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1


class TestTopNMaxFeaturesPrecedence:
    """Verify top_n takes precedence over max_features."""

    def test_top_n_and_max_features_precedence(self, small_data):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            step = StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                top_n=2,
                max_features=5,
                **FAST_GA,
            )

        # Should have emitted a warning about both being specified
        warning_msgs = [str(ww.message) for ww in w]
        assert any(
            "top_n" in msg and "max_features" in msg for msg in warning_msgs
        ), f"Expected warning about top_n/max_features, got: {warning_msgs}"

        prepared = step.prep(small_data)
        baked = prepared.bake(small_data)
        predictor_cols = [c for c in baked.columns if c != "y"]
        # top_n=2 should win - exactly 2 features
        assert len(predictor_cols) == 2


class TestSUSSelectionMethod:
    """Verify SUS (Stochastic Universal Sampling) selection method."""

    def test_sus_selection_method(self, small_data):
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            selection_method="sus",
            **FAST_GA,
        )
        prepared = step.prep(small_data)

        assert prepared._is_prepared
        assert len(prepared._selected_features) >= 1
        baked = prepared.bake(small_data)
        assert "y" in baked.columns
        assert baked.shape[0] == small_data.shape[0]


class TestColumnsAsCallable:
    """Verify columns parameter as callable selector."""

    def test_columns_as_callable(self, small_data):
        from py_recipes.selectors import all_numeric_predictors

        rec = recipe(small_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            columns=all_numeric_predictors(),
            **FAST_GA,
        )
        prepped = rec.prep(small_data)

        # Get the GA step
        ga_step = None
        for step in prepped.prepared_steps:
            if hasattr(step, "_selected_features"):
                ga_step = step
                break

        assert ga_step is not None
        assert ga_step._is_prepared
        assert len(ga_step._selected_features) >= 1

    def test_columns_as_explicit_list(self, small_data):
        # Use only x1, x2, x3 columns in a 3-column dataset
        data_3col = small_data[["y", "x1", "x2", "x3"]].copy()
        rec = recipe(data_3col, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            columns=["x1", "x2", "x3"],
            **FAST_GA,
        )
        prepped = rec.prep(data_3col)
        baked = prepped.bake(data_3col)

        # Selected features should be a subset of the specified columns
        predictor_cols = [c for c in baked.columns if c != "y"]
        assert all(c in ["x1", "x2", "x3"] for c in predictor_cols)
        assert len(predictor_cols) >= 1


# ===========================================================================
# Negative Tests
# ===========================================================================


class TestNegativeValidation:
    """Negative tests for invalid parameters."""

    def test_invalid_population_size_zero(self):
        with pytest.raises(ValueError, match="population_size"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                population_size=0,
            )

    def test_invalid_population_size_one(self):
        with pytest.raises(ValueError, match="population_size"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                population_size=1,
            )

    def test_invalid_generations_negative(self):
        with pytest.raises(ValueError, match="generations"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                generations=-1,
            )

    def test_invalid_generations_zero(self):
        with pytest.raises(ValueError, match="generations"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                generations=0,
            )

    def test_top_n_exceeds_features(self, small_data):
        """top_n > available features should still work (selects all available)."""
        step = StepSelectGeneticAlgorithm(
            outcome="y",
            model=linear_reg(),
            top_n=100,
            **FAST_GA,
        )
        prepared = step.prep(small_data)
        # Should not crash; selects up to what's available
        assert prepared._is_prepared
        # Cannot select more features than exist
        assert len(prepared._selected_features) <= 5

    def test_invalid_crossover_rate(self):
        with pytest.raises(ValueError, match="crossover_rate"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                crossover_rate=1.5,
            )

    def test_invalid_elitism(self):
        with pytest.raises(ValueError, match="elitism"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                elitism=-0.1,
            )

    def test_invalid_ensemble_strategy(self):
        with pytest.raises(ValueError, match="ensemble_strategy"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                ensemble_strategy="bogus",
            )

    def test_nsga2_with_ensemble(self):
        with pytest.raises(ValueError, match="not compatible with NSGA-II"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                use_nsga2=True,
                n_ensemble=3,
                population_size=8,
            )

    def test_nsga2_with_cost_objective_no_costs(self):
        with pytest.raises(ValueError, match="feature_costs is not provided"):
            StepSelectGeneticAlgorithm(
                outcome="y",
                model=linear_reg(),
                use_nsga2=True,
                nsga2_objectives=["performance", "cost"],
                population_size=8,
            )
