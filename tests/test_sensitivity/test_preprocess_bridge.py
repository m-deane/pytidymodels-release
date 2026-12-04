"""
Tests for PreprocessBridge: variable resolution and bake adapters.
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import (
    PreprocessBridge,
    UnresolvedVariableError,
    MissingHistoryBufferError,
)
from py_sensitivity.preprocess import VariableBinding


class TestFormulaWorkflow:
    """Bridge should work on formula-only workflows (no recipe)."""

    def test_resolves_formula_predictors(self, fitted_linear_workflow):
        bridge = PreprocessBridge(fitted_linear_workflow)
        bindings = bridge.resolve_variables(["x1", "x2"])

        names = [b.name for b in bindings]
        assert "x1" in names
        assert "x2" in names

    def test_resolve_all_returns_all_predictors(self, fitted_linear_workflow):
        bridge = PreprocessBridge(fitted_linear_workflow)
        bindings = bridge.resolve_variables(None)
        names = {b.name for b in bindings}
        assert {"x1", "x2", "x3"}.issubset(names)

    def test_unresolvable_name_raises(self, fitted_linear_workflow):
        bridge = PreprocessBridge(fitted_linear_workflow)
        with pytest.raises(UnresolvedVariableError):
            bridge.resolve_variables(["nope"])

    def test_no_history_required_for_formula_only(self, fitted_linear_workflow):
        bridge = PreprocessBridge(fitted_linear_workflow)
        assert bridge.required_history() == 0

    def test_bake_passes_through_formula(self, fitted_linear_workflow, linear_regression_data):
        bridge = PreprocessBridge(fitted_linear_workflow)
        baked = bridge.bake(linear_regression_data)
        # Formula bake via mold preserves predictors and outcome
        for col in ["x1", "x2", "x3", "y"]:
            assert col in baked.columns


class TestRecipeWithLagSteps:
    """
    Recipe ancestry walker should map raw column 'sales' to its derived
    baked descendants when a step_lag step is applied.
    """

    @pytest.fixture
    def fitted_lag_workflow(self, linear_data_with_recipe_features):
        from py_parsnip import linear_reg
        from py_recipes import recipe
        from py_workflows import workflow

        # Recipe carries the formula; workflow only takes the recipe.
        rec = (
            recipe(
                "y ~ sales + sales_lag_1 + sales_lag_7 + price + temp",
                linear_data_with_recipe_features,
            )
            .step_lag(["sales"], lags=[1, 7])
            .step_naomit()
        )
        spec = linear_reg().set_engine("sklearn")
        wf = workflow().add_recipe(rec).add_model(spec)
        return wf.fit(linear_data_with_recipe_features)

    def test_sales_resolves_to_lag_descendants(self, fitted_lag_workflow):
        bridge = PreprocessBridge(fitted_lag_workflow)
        bindings = bridge.resolve_variables(["sales"])

        assert len(bindings) == 1
        binding = bindings[0]
        assert binding.name == "sales"
        # Should include sales itself plus the two lag descendants
        assert "sales_lag_1" in binding.baked_columns
        assert "sales_lag_7" in binding.baked_columns
        assert binding.requires_history is True

    def test_lag_step_makes_history_required(self, fitted_lag_workflow):
        bridge = PreprocessBridge(fitted_lag_workflow)
        # max lag is 7
        assert bridge.required_history() == 7

    def test_price_resolves_to_self_only(self, fitted_lag_workflow):
        bridge = PreprocessBridge(fitted_lag_workflow)
        bindings = bridge.resolve_variables(["price"])
        assert bindings[0].baked_columns == ("price",)
        assert bindings[0].requires_history is False


class TestDeterministicExclusion:
    """Date-derived columns should be flagged as deterministic and skipped."""

    @pytest.fixture
    def fitted_date_workflow(self, linear_data_with_recipe_features):
        from py_parsnip import linear_reg
        from py_recipes import recipe
        from py_workflows import workflow

        rec = recipe(
            "y ~ sales + price + temp + date_month + date_dayofweek",
            linear_data_with_recipe_features,
        ).step_date(column="date", features=["month", "dayofweek"])
        spec = linear_reg().set_engine("sklearn")
        wf = workflow().add_recipe(rec).add_model(spec)
        return wf.fit(linear_data_with_recipe_features)

    def test_date_features_marked_deterministic(self, fitted_date_workflow):
        bridge = PreprocessBridge(fitted_date_workflow)
        bindings_map = bridge._compute_bindings()

        date_binding = bindings_map.get("date")
        assert date_binding is not None
        assert date_binding.is_deterministic is True

    def test_exclude_deterministic_drops_date(self, fitted_date_workflow):
        bridge = PreprocessBridge(fitted_date_workflow)
        bindings = bridge.resolve_variables(None, exclude_deterministic=True)
        names = {b.name for b in bindings}
        assert "date" not in names

    def test_exclude_deterministic_false_keeps_date(self, fitted_date_workflow):
        bridge = PreprocessBridge(fitted_date_workflow)
        bindings = bridge.resolve_variables(None, exclude_deterministic=False)
        names = {b.name for b in bindings}
        assert "date" in names


class TestExplicitExclusion:
    """The exclude_features blocklist should drop named variables."""

    def test_explicit_exclude(self, fitted_linear_workflow):
        bridge = PreprocessBridge(fitted_linear_workflow)
        bindings = bridge.resolve_variables(None, exclude_features=["x3"])
        names = {b.name for b in bindings}
        assert "x3" not in names
        assert "x1" in names
