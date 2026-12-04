"""Regression test guarding the MCP feature-selection step catalog.

Guards against catalog drift: every feature-selection step advertised by the
MCP catalog (``FEATURE_SELECTION_STEPS`` in ``py_mcp.tools._model_constants``,
surfaced via the ``list_feature_selection_steps`` MCP tool) must correspond to
a real ``step_*`` method on the ``Recipe`` class.

Background (FIX-16 / F-009): six steps were advertised by the catalog
(``step_select_aggregator``, ``step_select_consensus_boruta``,
``step_select_ensemble``, ``step_select_monotonic``, ``step_select_regime_aware``,
``step_select_screening``) whose implementing classes existed in
``py_recipes/steps/ensemble_selection.py`` but were never wired onto the
``Recipe`` class. Calling ``recipe().step_select_ensemble(...)`` therefore
raised ``AttributeError`` despite the MCP catalog claiming the step existed.
This test ensures the catalog can never again advertise a non-callable step.
"""

import pytest

from py_recipes import Recipe
from py_mcp.tools._model_constants import FEATURE_SELECTION_STEPS, STEP_CATEGORIES
from py_mcp.tools.metadata import list_feature_selection_steps


def _advertised_step_methods():
    """Yield (category, method_name) for every step in the MCP catalog."""
    for category, payload in FEATURE_SELECTION_STEPS.items():
        for step in payload.get("steps", []):
            yield category, step["method"]


def _step_categories_method_names():
    """All step names advertised in the STEP_CATEGORIES catalog."""
    return {name for entries in STEP_CATEGORIES.values() for name, _desc in entries}


def _fs_catalog_method_names():
    """All step names advertised in the FEATURE_SELECTION_STEPS catalog."""
    return {method for _cat, method in _advertised_step_methods()}


def _real_recipe_steps():
    """Source of truth: every ``step_*`` method on Recipe, including mixins.

    The front door lives on ``RecipeStepFrontDoor``. ``inspect.getsource``
    on ``Recipe`` only sees the class body in ``recipe.py``, so the set is
    taken from the live class.
    """
    import inspect

    return {
        name
        for name, value in inspect.getmembers(Recipe, inspect.isfunction)
        if name.startswith("step_")
    }


def test_every_advertised_fs_step_exists_on_recipe():
    """Every advertised feature-selection step must be a Recipe method."""
    missing = [
        (category, method)
        for category, method in _advertised_step_methods()
        if not hasattr(Recipe, method)
    ]
    assert not missing, (
        "MCP feature-selection catalog advertises step methods that do not "
        "exist on the Recipe class (catalog drift). Either wire these steps "
        f"onto Recipe or remove them from FEATURE_SELECTION_STEPS: {missing}"
    )


def test_advertised_fs_steps_use_step_prefix():
    """Advertised feature-selection methods follow the ``step_*`` convention."""
    bad = [
        (category, method)
        for category, method in _advertised_step_methods()
        if not method.startswith("step_")
    ]
    assert not bad, f"Feature-selection catalog entries must be step_* methods: {bad}"


def test_previously_phantom_fs_steps_stay_wired():
    """The six steps that used to be catalog-only must stay wired on Recipe.

    They may appear in FEATURE_SELECTION_STEPS only when ``Recipe`` actually
    exposes them (FIX-16 / F-009). Advertising an unwired name is the failure.
    """
    previously_phantom = {
        "step_select_aggregator",
        "step_select_consensus_boruta",
        "step_select_ensemble",
        "step_select_monotonic",
        "step_select_regime_aware",
        "step_select_screening",
    }
    advertised = {method for _, method in _advertised_step_methods()}
    unwired = sorted(
        method
        for method in previously_phantom
        if method in advertised and not hasattr(Recipe, method)
    )
    assert not unwired, (
        "Previously-phantom feature-selection steps were advertised in the MCP "
        f"catalog without being wired onto Recipe: {unwired}"
    )


@pytest.mark.parametrize("category,method", list(_advertised_step_methods()))
def test_each_advertised_fs_step_individually(category, method):
    """Parametrized per-step check for clearer failure attribution."""
    assert hasattr(Recipe, method), (
        f"Catalog category '{category}' advertises '{method}', " "but Recipe has no such method."
    )


# ---------------------------------------------------------------------------
# F-049: real steps the ultra-review found missing from STEP_CATEGORIES
# ---------------------------------------------------------------------------


# The 7 real Recipe steps that F-049 flagged as absent from the MCP step
# catalog. Each must be both a real Recipe method (hasattr) AND present in the
# combined catalog now.
F049_RESTORED_STEPS = [
    "step_target_encode",
    "step_woe",
    "step_impute_mice",
    "step_select_corr_cluster",
    "step_select_ts_cv",
    "step_select_purged_background_shap",
    "step_select_sage",
]


class TestF049MissingStepsRestored:
    """The 7 F-049 steps are now both real on Recipe and catalogued by MCP."""

    @pytest.mark.parametrize("step_name", F049_RESTORED_STEPS)
    def test_restored_step_is_real_on_recipe(self, step_name):
        assert hasattr(Recipe, step_name), f"{step_name} is not a real method on Recipe"

    @pytest.mark.parametrize("step_name", F049_RESTORED_STEPS)
    def test_restored_step_in_catalog(self, step_name):
        combined = _step_categories_method_names() | _fs_catalog_method_names()
        assert (
            step_name in combined
        ), f"{step_name} should be present in the MCP catalog after the F-049 fix"

    def test_target_encode_and_woe_in_encoding_category(self):
        encoding_names = {name for name, _desc in STEP_CATEGORIES["encoding"]}
        assert "step_target_encode" in encoding_names
        assert "step_woe" in encoding_names

    def test_no_real_step_missing_from_combined_catalog(self):
        """Every real Recipe step must appear in one of the MCP catalogs."""
        combined = _step_categories_method_names() | _fs_catalog_method_names()
        missing = sorted(_real_recipe_steps() - combined)
        assert not missing, f"Real Recipe steps absent from MCP catalogs (catalog drift): {missing}"


# ---------------------------------------------------------------------------
# F-050: list_feature_selection_steps Literal must reach every FS category
# ---------------------------------------------------------------------------


class TestF050FeatureSelectionCategoriesReachable:
    """The two FS categories F-050 found unreachable via the typed filter."""

    @pytest.mark.parametrize("category", ["timeseries_selection", "statistical_guarantees"])
    def test_new_category_is_a_real_catalog_key(self, category):
        assert category in FEATURE_SELECTION_STEPS

    @pytest.mark.parametrize("category", ["timeseries_selection", "statistical_guarantees"])
    def test_new_category_accepted_by_tool(self, category):
        # Must not raise — the category is now a reachable filter value.
        result = list_feature_selection_steps(category=category)
        assert isinstance(result, str)
        cat_title = category.replace("_", " ").title()
        assert cat_title in result

    def test_every_catalog_category_is_filterable(self):
        """No FS catalog key should be unreachable via the typed filter."""
        for category in FEATURE_SELECTION_STEPS:
            result = list_feature_selection_steps(category=category)
            assert isinstance(result, str)
            assert len(result) > 50
