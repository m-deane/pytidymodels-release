"""
Pickle Round-Trip Conformance Tests

Verifies that core py-tidymodels objects survive pickle.dumps/pickle.loads
round-trips with equivalent attributes preserved. This guards against
regressions in serialization (e.g. MappingProxyType, frozen dataclasses,
PreparedRecipe internal state).

Objects tested:
- ModelSpec (frozen dataclass with MappingProxyType args)
- Recipe (mutable dataclass with formula and steps)
- PreparedRecipe (fitted recipe with prepared_steps and template)
- Workflow (frozen dataclass composing preprocessor + model spec)
"""

import pickle

import numpy as np
import pandas as pd
import pytest

from py_parsnip import ModelSpec, linear_reg
from py_recipes import Recipe
from py_workflows import Workflow


@pytest.fixture
def sample_data():
    """Simple DataFrame used across all pickle tests."""
    return pd.DataFrame(
        {
            "y": [1, 2, 3, 4, 5],
            "x1": [2, 4, 6, 8, 10],
            "x2": [1, 1, 2, 2, 3],
        }
    )


@pytest.fixture
def spec():
    """A linear_reg ModelSpec with default engine."""
    return linear_reg()


@pytest.fixture
def spec_with_args():
    """A linear_reg ModelSpec with explicit args to exercise MappingProxyType."""
    return linear_reg().set_engine("sklearn", penalty=0.5, mixture=0.3)


# ---------------------------------------------------------------------------
# ModelSpec
# ---------------------------------------------------------------------------


class TestPickleModelSpec:
    """Pickle round-trip for ModelSpec (frozen dataclass, MappingProxyType args)."""

    def test_pickle_dumps_does_not_raise(self, spec):
        """pickle.dumps should succeed on a default ModelSpec."""
        data = pickle.dumps(spec)
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_pickle_round_trip_preserves_attributes(self, spec):
        """Deserialized ModelSpec should have identical scalar attributes."""
        restored = pickle.loads(pickle.dumps(spec))

        assert restored.model_type == spec.model_type
        assert restored.engine == spec.engine
        assert restored.mode == spec.mode
        assert restored.date_col == spec.date_col
        assert restored.inner_n_jobs == spec.inner_n_jobs

    def test_pickle_round_trip_preserves_args(self, spec_with_args):
        """MappingProxyType args should survive the round-trip."""
        restored = pickle.loads(pickle.dumps(spec_with_args))

        assert dict(restored.args) == dict(spec_with_args.args)
        assert restored.args["penalty"] == 0.5
        assert restored.args["mixture"] == 0.3

    def test_pickle_round_trip_type(self, spec):
        """Deserialized object should be an instance of ModelSpec."""
        restored = pickle.loads(pickle.dumps(spec))
        assert isinstance(restored, ModelSpec)

    def test_pickle_round_trip_equality(self, spec_with_args):
        """Frozen dataclass equality should hold after round-trip."""
        restored = pickle.loads(pickle.dumps(spec_with_args))
        assert restored == spec_with_args


# ---------------------------------------------------------------------------
# Recipe (unprepped)
# ---------------------------------------------------------------------------


class TestPickleRecipe:
    """Pickle round-trip for an unprepped Recipe."""

    def test_pickle_dumps_does_not_raise(self, sample_data):
        """pickle.dumps should succeed on a bare Recipe."""
        rec = Recipe("y ~ x1 + x2", sample_data)
        data = pickle.dumps(rec)
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_pickle_round_trip_preserves_formula(self, sample_data):
        """Formula string should be identical after round-trip."""
        rec = Recipe("y ~ x1 + x2", sample_data)
        restored = pickle.loads(pickle.dumps(rec))

        assert restored.formula == rec.formula
        assert restored.formula == "y ~ x1 + x2"

    def test_pickle_round_trip_preserves_steps(self, sample_data):
        """Steps list length should match after round-trip."""
        rec = Recipe("y ~ x1 + x2", sample_data).step_normalize(["x1", "x2"])
        restored = pickle.loads(pickle.dumps(rec))

        assert len(restored.steps) == len(rec.steps)
        assert len(restored.steps) == 1

    def test_pickle_round_trip_preserves_template_shape(self, sample_data):
        """Template DataFrame shape should be preserved."""
        rec = Recipe("y ~ x1 + x2", sample_data)
        restored = pickle.loads(pickle.dumps(rec))

        assert restored.template is not None
        assert restored.template.shape == sample_data.shape

    def test_pickle_round_trip_type(self, sample_data):
        """Deserialized object should be an instance of Recipe."""
        rec = Recipe("y ~ x1 + x2", sample_data)
        restored = pickle.loads(pickle.dumps(rec))
        assert isinstance(restored, Recipe)


# ---------------------------------------------------------------------------
# PreparedRecipe (prepped)
# ---------------------------------------------------------------------------


class TestPicklePreppedRecipe:
    """Pickle round-trip for a prepped (fitted) Recipe."""

    def test_pickle_dumps_does_not_raise(self, sample_data):
        """pickle.dumps should succeed on a PreparedRecipe."""
        rec = Recipe("y ~ x1 + x2", sample_data).step_normalize(["x1", "x2"])
        prepped = rec.prep(sample_data)

        data = pickle.dumps(prepped)
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_pickle_round_trip_preserves_prepared_steps(self, sample_data):
        """prepared_steps count should match after round-trip."""
        rec = Recipe("y ~ x1 + x2", sample_data).step_normalize(["x1", "x2"])
        prepped = rec.prep(sample_data)
        restored = pickle.loads(pickle.dumps(prepped))

        assert len(restored.prepared_steps) == len(prepped.prepared_steps)

    def test_pickle_round_trip_preserves_template_shape(self, sample_data):
        """Template DataFrame shape should be preserved on PreparedRecipe."""
        rec = Recipe("y ~ x1 + x2", sample_data).step_normalize(["x1", "x2"])
        prepped = rec.prep(sample_data)
        restored = pickle.loads(pickle.dumps(prepped))

        assert restored.template.shape == prepped.template.shape

    def test_pickle_round_trip_bake_produces_same_output(self, sample_data):
        """bake() on the deserialized PreparedRecipe should produce the same result."""
        rec = Recipe("y ~ x1 + x2", sample_data).step_normalize(["x1", "x2"])
        prepped = rec.prep(sample_data)

        original_baked = prepped.bake(sample_data)

        restored = pickle.loads(pickle.dumps(prepped))
        restored_baked = restored.bake(sample_data)

        pd.testing.assert_frame_equal(original_baked, restored_baked)

    def test_pickle_round_trip_preserves_original_recipe_formula(self, sample_data):
        """The nested recipe.formula inside PreparedRecipe should survive."""
        rec = Recipe("y ~ x1 + x2", sample_data).step_normalize(["x1", "x2"])
        prepped = rec.prep(sample_data)
        restored = pickle.loads(pickle.dumps(prepped))

        assert restored.recipe.formula == "y ~ x1 + x2"


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


class TestPickleWorkflow:
    """Pickle round-trip for Workflow (frozen dataclass, formula + ModelSpec)."""

    def test_pickle_dumps_does_not_raise(self, spec):
        """pickle.dumps should succeed on a Workflow with formula + model."""
        wf = Workflow().add_formula("y ~ .").add_model(spec)
        data = pickle.dumps(wf)
        assert isinstance(data, bytes)
        assert len(data) > 0

    def test_pickle_round_trip_preserves_preprocessor(self, spec):
        """Formula preprocessor should be identical after round-trip."""
        wf = Workflow().add_formula("y ~ .").add_model(spec)
        restored = pickle.loads(pickle.dumps(wf))

        assert restored.preprocessor == wf.preprocessor
        assert restored.preprocessor == "y ~ ."

    def test_pickle_round_trip_preserves_model_spec(self, spec):
        """Nested ModelSpec should be fully preserved."""
        wf = Workflow().add_formula("y ~ .").add_model(spec)
        restored = pickle.loads(pickle.dumps(wf))

        assert restored.spec == spec
        assert restored.spec.model_type == spec.model_type
        assert restored.spec.engine == spec.engine

    def test_pickle_round_trip_type(self, spec):
        """Deserialized object should be an instance of Workflow."""
        wf = Workflow().add_formula("y ~ .").add_model(spec)
        restored = pickle.loads(pickle.dumps(wf))
        assert isinstance(restored, Workflow)

    def test_pickle_round_trip_equality(self, spec):
        """Frozen dataclass equality should hold after round-trip."""
        wf = Workflow().add_formula("y ~ .").add_model(spec)
        restored = pickle.loads(pickle.dumps(wf))
        assert restored == wf

    def test_pickle_round_trip_preserves_optional_fields(self, spec):
        """Optional fields (case_weights, model_name, model_group_name) should survive."""
        wf = (
            Workflow()
            .add_formula("y ~ .")
            .add_model(spec)
            .add_model_name("baseline")
            .add_model_group_name("linear_models")
        )
        restored = pickle.loads(pickle.dumps(wf))

        assert restored.model_name == "baseline"
        assert restored.model_group_name == "linear_models"
        assert restored.case_weights is None
