"""
Backward-compatibility tests for py_story.analysis migration.

After Phase 4 of the py_sensitivity rollout, the py_story.analysis module
becomes a shim that delegates to py_sensitivity engines. These tests verify
that the legacy py_story API still produces the same column shapes and
returns sensible content.

Acceptance criteria:
- py_story.analysis.analyze_importance(method='permutation') returns a
  DataFrame with the legacy columns (feature, permutation_importance,
  importance, rank, importance_category)
- py_story.analysis.analyze_relationships(method='pdp') returns a dict of
  per-feature DataFrames with feature_value/effect columns
- py_story.analysis.compute_ale returns a DataFrame with feature_value/
  ale/n_samples columns
"""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def linear_data():
    rng = np.random.default_rng(7)
    n = 150
    df = pd.DataFrame(
        {
            "x1": rng.standard_normal(n),
            "x2": rng.standard_normal(n),
            "x3": rng.standard_normal(n),
        }
    )
    df["y"] = 2.5 * df["x1"] + 1.0 * df["x2"] + 0.2 * df["x3"] + rng.standard_normal(n) * 0.5
    return df


@pytest.fixture
def linear_fit(linear_data):
    from py_parsnip import linear_reg

    return linear_reg().set_engine("sklearn").fit(linear_data, "y ~ x1 + x2 + x3")


class TestImportanceShim:
    """py_story.analysis.analyze_importance still returns the legacy schema."""

    def test_permutation_method(self, linear_fit, linear_data):
        from py_story.analysis import analyze_importance

        result = analyze_importance(linear_fit, linear_data, "y", method="permutation")
        assert isinstance(result, pd.DataFrame)
        # Legacy columns
        for col in (
            "feature",
            "permutation_importance",
            "importance",
            "rank",
            "importance_category",
        ):
            assert col in result.columns, f"missing column {col}"

    def test_permutation_ranks_x1_first(self, linear_fit, linear_data):
        from py_story.analysis import analyze_importance

        result = analyze_importance(linear_fit, linear_data, "y", method="permutation")
        assert result.iloc[0]["feature"] == "x1"

    def test_permutation_top_n(self, linear_fit, linear_data):
        from py_story.analysis import analyze_importance

        result = analyze_importance(linear_fit, linear_data, "y", method="permutation", top_n=2)
        assert len(result) == 2

    def test_permutation_categories_canonical(self, linear_fit, linear_data):
        from py_story.analysis import analyze_importance

        result = analyze_importance(linear_fit, linear_data, "y", method="permutation")
        assert set(result["importance_category"].unique()).issubset(
            {"critical", "moderate", "minor"}
        )


class TestRelationshipShim:
    """analyze_relationships(method='pdp'/'ice'/'ale') returns the legacy dict."""

    def test_pdp_returns_dict(self, linear_fit, linear_data):
        from py_story.analysis import analyze_relationships

        result = analyze_relationships(
            linear_fit, linear_data, "y", features=["x1", "x2"], method="pdp"
        )
        assert isinstance(result, dict)
        assert "x1" in result
        assert "x2" in result

    def test_pdp_columns(self, linear_fit, linear_data):
        from py_story.analysis import analyze_relationships

        result = analyze_relationships(linear_fit, linear_data, "y", features=["x1"], method="pdp")
        df = result["x1"]
        assert "feature_value" in df.columns
        assert "effect" in df.columns
        # _add_relationship_type adds these
        assert "relationship_type" in df.columns

    def test_ice_wide_format(self, linear_fit, linear_data):
        # Use the analyzer class directly to access sample_size
        from py_story.analysis import RelationshipAnalyzer

        analyzer = RelationshipAnalyzer(linear_fit, linear_data, "y")
        result = analyzer.analyze(
            features=["x1"],
            method="ice",
            sample_size=10,
            grid_resolution=10,
        )
        df = result["x1"]
        assert "feature_value" in df.columns
        assert "average" in df.columns
        # At least one obs_N column
        obs_cols = [c for c in df.columns if c.startswith("obs_")]
        assert len(obs_cols) > 0

    def test_ale_columns(self, linear_fit, linear_data):
        from py_story.analysis import analyze_relationships

        result = analyze_relationships(
            linear_fit,
            linear_data,
            "y",
            features=["x1"],
            method="ale",
            grid_resolution=10,
        )
        df = result["x1"]
        assert "feature_value" in df.columns
        # ALE method returns 'effect' for compatibility with PDP consumers
        assert "effect" in df.columns


class TestComputeAleShim:
    """py_story.analysis.compute_ale still returns the legacy schema."""

    def test_compute_ale_columns(self, linear_fit, linear_data):
        from py_story.analysis import compute_ale

        df = compute_ale(linear_fit, linear_data, feature="x1", n_bins=8)
        assert "feature_value" in df.columns
        assert "ale" in df.columns
        assert "n_samples" in df.columns

    def test_compute_ale_centered(self, linear_fit, linear_data):
        from py_story.analysis import compute_ale

        df = compute_ale(linear_fit, linear_data, feature="x1", n_bins=8)
        # ALE values are centered to mean ~ 0
        assert abs(df["ale"].mean()) < 0.5

    def test_compute_ale_unknown_feature_raises(self, linear_fit, linear_data):
        from py_story.analysis import compute_ale

        with pytest.raises(ValueError, match="not in data"):
            compute_ale(linear_fit, linear_data, feature="nope")

    def test_compute_ale_all_features(self, linear_fit, linear_data):
        from py_story.analysis import compute_ale_all_features

        result = compute_ale_all_features(linear_fit, linear_data, features=["x1", "x2"], n_bins=5)
        assert isinstance(result, dict)
        assert "x1" in result
        assert "x2" in result
        for df in result.values():
            assert "feature_value" in df.columns
            assert "ale" in df.columns


# ---------------------------------------------------------------------- #
# Recipe-path backward compat                                            #
# ---------------------------------------------------------------------- #


@pytest.fixture
def recipe_data():
    """Dataset where y depends on lag(sales, 1) — exactly the recipe
    workflow the pre-migration implementation could not express via its
    baked-column feature names without exposing internals."""
    rng = np.random.default_rng(4)
    n = 150
    sales = rng.standard_normal(n).cumsum() + 100
    price = rng.standard_normal(n) * 2 + 10
    y = np.zeros(n)
    for t in range(1, n):
        y[t] = 0.5 * sales[t - 1] + 1.2 * price[t] + rng.standard_normal()
    return pd.DataFrame({"y": y, "sales": sales, "price": price})


@pytest.fixture
def recipe_workflow_fit(recipe_data):
    """linear_reg + recipe(step_lag(sales) + step_naomit)."""
    from py_parsnip import linear_reg
    from py_recipes import recipe
    from py_workflows import workflow

    rec = recipe("y ~ sales + price", recipe_data).step_lag(["sales"], lags=[1]).step_naomit()
    spec = linear_reg().set_engine("sklearn")
    wf = workflow().add_recipe(rec).add_model(spec)
    return wf.fit(recipe_data)


class TestImportanceShimOnRecipe:
    """
    The migration changes the semantics of analyze_importance on a
    recipe workflow: the ``feature`` column now carries user-facing
    names (e.g. 'sales') rather than baked descendants ('sales_lag_1').
    These tests pin the new contract so a future regression is caught.
    """

    def test_recipe_permutation_returns_user_facing_names(self, recipe_workflow_fit, recipe_data):
        from py_story.analysis import analyze_importance

        result = analyze_importance(recipe_workflow_fit, recipe_data, "y", method="permutation")
        features = set(result["feature"])
        # User-facing names survive the rollup
        assert "sales" in features
        assert "price" in features
        # The baked descendants should NOT leak through as separate rows
        assert "sales_lag_1" not in features

    def test_recipe_permutation_rank_ordering(self, recipe_workflow_fit, recipe_data):
        from py_story.analysis import analyze_importance

        result = analyze_importance(recipe_workflow_fit, recipe_data, "y", method="permutation")
        # The data-generating process has sales (via its lag) and price
        # as real drivers; both should land in the top importance rows.
        top2 = list(result.sort_values("rank")["feature"].head(2))
        assert set(top2) == {"sales", "price"}

    def test_recipe_analyze_relationships_pdp(self, recipe_workflow_fit, recipe_data):
        """analyze_relationships('pdp') on a recipe should return curves
        keyed on user-facing names with feature_value/effect columns."""
        from py_story.analysis import analyze_relationships

        result = analyze_relationships(
            recipe_workflow_fit,
            recipe_data,
            "y",
            features=["price"],
            method="pdp",
        )
        assert isinstance(result, dict)
        assert "price" in result
        df = result["price"]
        assert "feature_value" in df.columns
        assert "effect" in df.columns
