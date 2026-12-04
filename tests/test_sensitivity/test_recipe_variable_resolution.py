"""
End-to-end recipe variable resolution test.

Combines step_lag, step_normalize, and step_naomit into a single recipe and
verifies that:
- 'sales' resolves to its lag descendants
- PFI rolls up the lag descendants into a single 'sales' importance score
- 'price' resolves to itself only (no lag/rolling)
- The bridge correctly reports required history
"""

import pytest

from py_sensitivity import sensitivity, PreprocessBridge


@pytest.fixture
def fitted_recipe_workflow(linear_data_with_recipe_features):
    """Workflow with a real recipe: step_lag + step_normalize + step_naomit."""
    from py_parsnip import linear_reg
    from py_recipes import recipe
    from py_workflows import workflow

    rec = (
        recipe(
            "y ~ sales + sales_lag_1 + sales_lag_7 + price + temp",
            linear_data_with_recipe_features,
        )
        .step_lag(["sales"], lags=[1, 7])
        .step_normalize(["price", "temp"])
        .step_naomit()
    )
    spec = linear_reg().set_engine("sklearn")
    wf = workflow().add_recipe(rec).add_model(spec)
    return wf.fit(linear_data_with_recipe_features)


class TestRecipeAncestry:
    """Ancestry walker should map raw->baked correctly."""

    def test_sales_has_lag_descendants(self, fitted_recipe_workflow):
        bridge = PreprocessBridge(fitted_recipe_workflow)
        bindings = bridge.resolve_variables(["sales"])
        binding = bindings[0]

        assert "sales_lag_1" in binding.baked_columns
        assert "sales_lag_7" in binding.baked_columns

    def test_required_history_is_max_lag(self, fitted_recipe_workflow):
        bridge = PreprocessBridge(fitted_recipe_workflow)
        assert bridge.required_history() == 7

    def test_price_is_self_only(self, fitted_recipe_workflow):
        bridge = PreprocessBridge(fitted_recipe_workflow)
        bindings = bridge.resolve_variables(["price"])
        # step_normalize keeps the column name unchanged
        assert "price" in bindings[0].baked_columns
        assert bindings[0].requires_history is False


class TestSensitivityRollup:
    """PFI on a recipe workflow should report user-facing variable names."""

    def test_sales_appears_as_one_row(
        self, fitted_recipe_workflow, linear_data_with_recipe_features
    ):
        # Drop NaN rows from lag step before sensitivity (training data
        # has NaNs at the start)
        clean = linear_data_with_recipe_features.dropna().reset_index(drop=True)

        result = fitted_recipe_workflow.sensitivity(
            clean,
            method="pfi",
            variables=["sales", "price"],
            n_repeats=3,
            random_state=42,
        )

        feature_names = list(result.scores["feature"])
        assert "sales" in feature_names
        assert "price" in feature_names
        # Rollup: one row per user-facing name, not per baked column
        assert "sales_lag_1" not in feature_names
        assert "sales_lag_7" not in feature_names

    def test_baked_feature_lists_descendants(
        self, fitted_recipe_workflow, linear_data_with_recipe_features
    ):
        clean = linear_data_with_recipe_features.dropna().reset_index(drop=True)

        result = fitted_recipe_workflow.sensitivity(
            clean,
            method="pfi",
            variables=["sales"],
            n_repeats=3,
            random_state=42,
        )
        baked = result.scores.iloc[0]["baked_feature"]
        # baked_feature is a comma-joined list of descendants
        assert "sales_lag_1" in baked or "sales_lag_7" in baked
