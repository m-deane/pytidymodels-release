"""
Studio tests for recipe-combinations + PARAMETER-combinations (2026-06-24).

Exercises the same functionality demonstrated in the reference notebook
`_md/08-recipe-combinations-example.ipynb`, with EXPLICIT emphasis on the
PARAMETER-combination idiom that the notebook never demonstrates and the
existing `test_recipe_generator.py` does not cover.

The documented parameter-combination mechanism (recipe_generator.py docstrings
lines 63-74 and 405-411) is: there is NO dedicated parameter-grid object.
A user expresses a grid of parameter VALUES by listing the SAME step class
instantiated with DIFFERENT params as separate alternatives WITHIN ONE GROUP.
The generator cross-products the options and never inspects params, so each
parameter variant becomes a distinct Recipe carrying its own param values.

These tests assert that behavior end-to-end: not just that distinct recipes
are produced, but that the differing parameter values are actually carried
into the generated Recipe objects' steps.
"""

import pytest
import pandas as pd
import numpy as np

from py_workflowsets import (
    generate_recipe_combinations,
    generate_recipe_grid,
    count_recipe_combinations,
    all_combinations,
    WorkflowSet,
)
from py_recipes import Recipe
from py_recipes.steps import (
    StepNormalize,
    StepRange,
    StepDummy,
    StepPCA,
    StepLag,
    StepVif,
    StepLog,
)
from py_parsnip.models.linear_reg import linear_reg
from py_parsnip.models.rand_forest import rand_forest


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture
def sample_data():
    """200-row dataset mirroring the reference notebook (cell-3)."""
    rng = np.random.default_rng(42)
    n = 200
    return pd.DataFrame(
        {
            "sales": 1000 + rng.standard_normal(n) * 200,
            "price": 50 + rng.standard_normal(n) * 10,
            "promotion": rng.standard_normal(n) * 5,
            "temperature": 70 + rng.standard_normal(n) * 15,
            "humidity": 50 + rng.standard_normal(n) * 20,
            "day_of_week": rng.choice(["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"], n),
            "is_holiday": rng.choice([0, 1], n, p=[0.9, 0.1]),
        }
    )


def _pca_num_comps(recipe):
    """All num_comp values of StepPCA steps in a recipe, in order."""
    return [s.num_comp for s in recipe.steps if isinstance(s, StepPCA)]


def _lag_lags(recipe):
    """All lags lists of StepLag steps in a recipe, in order."""
    return [list(s.lags) for s in recipe.steps if isinstance(s, StepLag)]


# ===========================================================================
# 1. Cross-product count == count_recipe_combinations for a multi-stage grid
# ===========================================================================
class TestCrossProductCount:
    def test_generated_count_matches_count_helper_three_stages(self):
        """generate yields exactly count_recipe_combinations(step_groups)."""
        step_groups = [
            [StepDummy(columns=["day_of_week"])],  # 1 option
            [StepNormalize(), StepRange()],  # 2 options
            [StepPCA(num_comp=3), StepVif()],  # 2 options
        ]
        expected = count_recipe_combinations(step_groups)
        assert expected == 1 * 2 * 2 == 4

        recipes = generate_recipe_combinations(
            formula="sales ~ .",
            step_groups=step_groups,
            group_names=["encode", "scale", "reduce"],
        )
        assert len(recipes) == expected

    def test_count_helper_pure_product(self):
        step_groups = [
            [StepNormalize(), StepRange()],
            [StepPCA(num_comp=3), StepPCA(num_comp=5), StepVif()],
        ]
        assert count_recipe_combinations(step_groups) == 2 * 3 == 6
        recipes = generate_recipe_combinations("sales ~ .", step_groups)
        assert len(recipes) == 6


# ===========================================================================
# 2. PARAMETER COMBINATIONS  (the key ask)
# ===========================================================================
class TestParameterCombinations:
    """Same step class, different param VALUES -> distinct param-bearing recipes."""

    def test_two_pca_param_variants_are_distinct_recipes(self):
        """StepPCA(num_comp=3) vs StepPCA(num_comp=5) -> 2 recipes."""
        step_groups = [[StepPCA(num_comp=3), StepPCA(num_comp=5)]]

        assert count_recipe_combinations(step_groups) == 2
        recipes = generate_recipe_combinations("sales ~ .", step_groups)
        assert len(recipes) == 2

        # Two DISTINCT recipe keys (names disambiguated by numeric suffix).
        assert len(set(recipes.keys())) == 2

    def test_pca_param_values_carried_into_recipes(self):
        """PROVE the differing num_comp is actually carried into the Recipe."""
        step_groups = [[StepPCA(num_comp=3), StepPCA(num_comp=5)]]
        recipes = generate_recipe_combinations("sales ~ .", step_groups)

        # Each recipe holds exactly one StepPCA; collect their num_comp values.
        num_comps = sorted(_pca_num_comps(r)[0] for r in recipes.values())
        assert num_comps == [3, 5], (
            "param-combination must carry the distinct num_comp values "
            f"into the recipes; got {num_comps}"
        )

        # Cross-check: the set of num_comp values across recipes differs.
        per_recipe = {name: _pca_num_comps(r)[0] for name, r in recipes.items()}
        assert len(set(per_recipe.values())) == 2

    def test_lag_param_variants_carry_distinct_lags(self):
        """StepLag(lags=[1,7]) vs StepLag(lags=[1,7,14]) -> distinct lags."""
        step_groups = [[StepLag(lags=[1, 7]), StepLag(lags=[1, 7, 14])]]
        recipes = generate_recipe_combinations("sales ~ .", step_groups)

        assert len(recipes) == 2
        lags_seen = sorted((tuple(_lag_lags(r)[0]) for r in recipes.values()))
        assert lags_seen == [
            (1, 7),
            (1, 7, 14),
        ], f"lags must be carried distinctly into recipes; got {lags_seen}"

    def test_param_grid_cross_product_via_recipe_grid(self):
        """A 2x2 PARAM grid (pca x lag) cross-products to 4 param-combos."""
        step_options = {
            "lag": [StepLag(lags=[1, 7]), StepLag(lags=[1, 7, 14])],
            "pca": [StepPCA(num_comp=3), StepPCA(num_comp=5)],
        }
        recipes = generate_recipe_grid("sales ~ .", step_options)
        assert len(recipes) == 4

        # Collect (lags, num_comp) pairs actually present in each recipe.
        pairs = set()
        for r in recipes.values():
            lags = tuple(_lag_lags(r)[0])
            ncomp = _pca_num_comps(r)[0]
            pairs.add((lags, ncomp))

        # All four parameter combinations must be represented exactly once.
        assert pairs == {
            ((1, 7), 3),
            ((1, 7), 5),
            ((1, 7, 14), 3),
            ((1, 7, 14), 5),
        }

    def test_param_variants_distinct_from_step_type_variants(self):
        """
        Contrast with the notebook idiom: prove this is a PARAMETER combo,
        not merely two different step TYPES. Same class, only param differs.
        """
        step_groups = [[StepPCA(num_comp=2), StepPCA(num_comp=4)]]
        recipes = generate_recipe_combinations("sales ~ .", step_groups)

        classes = set()
        comps = set()
        for r in recipes.values():
            for s in r.steps:
                if isinstance(s, StepPCA):
                    classes.add(s.__class__.__name__)
                    comps.add(s.num_comp)
        # Exactly ONE step class across both recipes (same type)...
        assert classes == {"StepPCA"}
        # ...but TWO distinct parameter values (genuine param combination).
        assert comps == {2, 4}

    def test_all_combinations_helper_param_variant_powerset(self):
        """
        all_combinations() is the documented helper for param variants
        (recipe_generator.py docstring lines 63-74). Prove it builds a
        powerset of two param-differing StepLag alternatives.
        """
        opts = all_combinations([StepLag(lags=[1, 7]), StepLag(lags=[1, 7, 14])])
        # 2 steps -> 2^2 = 4 options: None, lag-a, lag-b, [lag-a, lag-b].
        assert len(opts) == 4
        assert opts[0] is None  # include_none=True, min_steps=0

        recipes = generate_recipe_grid("sales ~ .", {"lag": opts})
        # 4 options -> 4 recipes (one per powerset member).
        assert len(recipes) == 4

        # The combo option ([lag-a, lag-b]) yields a recipe with BOTH lags.
        max_lag_steps = max(len(_lag_lags(r)) for r in recipes.values())
        assert max_lag_steps == 2


# ===========================================================================
# 3. Optional stages via None skip a stage (count reflects the skip)
# ===========================================================================
class TestOptionalStages:
    def test_none_in_group_doubles_then_skips_stage(self):
        """[Step, None] -> 2 options; the None variant omits that stage."""
        step_groups = [
            [StepDummy(columns=["day_of_week"])],
            [StepNormalize(), None],
            [StepLog(columns=["price"], offset=1), None],
        ]
        assert count_recipe_combinations(step_groups) == 1 * 2 * 2 == 4
        recipes = generate_recipe_combinations("sales ~ .", step_groups)
        assert len(recipes) == 4

        step_counts = sorted(len(r.steps) for r in recipes.values())
        # dummy + {normalize?,log?}: 1, 2, 2, 3 steps across the 4 recipes.
        assert step_counts == [1, 2, 2, 3]

        # The all-None-optional recipe keeps only the required StepDummy.
        min_recipe = min(recipes.values(), key=lambda r: len(r.steps))
        assert len(min_recipe.steps) == 1
        assert isinstance(min_recipe.steps[0], StepDummy)

    def test_include_none_options_flag_adds_skip_everywhere(self):
        """include_none_options=True appends None to each group lacking it."""
        step_groups = [
            [StepNormalize()],
            [StepPCA(num_comp=3)],
        ]
        recipes = generate_recipe_combinations("sales ~ .", step_groups, include_none_options=True)
        # Each 1-option group gains a None -> 2 x 2 = 4 combinations.
        assert len(recipes) == 4
        # One combination is "skip both" -> the base recipe with 0 steps.
        assert any(len(r.steps) == 0 for r in recipes.values())


# ===========================================================================
# 4. generate_recipe_grid dict interface
# ===========================================================================
class TestRecipeGridInterface:
    def test_dict_interface_produces_expected_recipes(self):
        step_options = {
            "scale": [StepNormalize(), StepRange()],
            "reduce": [StepPCA(num_comp=3), StepVif()],
        }
        recipes = generate_recipe_grid("sales ~ .", step_options)
        assert len(recipes) == 4
        # Names derive from the dict KEYS (stage names), disambiguated.
        assert all(name.startswith("recipe_") for name in recipes)
        # Each recipe has exactly 2 steps (one scale + one reduce).
        assert all(len(r.steps) == 2 for r in recipes.values())

    def test_dict_interface_with_none_option(self):
        step_options = {
            "scale": [StepNormalize()],
            "reduce": [StepPCA(num_comp=3), None],
        }
        recipes = generate_recipe_grid("sales ~ .", step_options)
        assert len(recipes) == 2
        step_counts = sorted(len(r.steps) for r in recipes.values())
        assert step_counts == [1, 2]  # scale-only, and scale+reduce


# ===========================================================================
# 5. WorkflowSet.from_cross builds N workflows over generated recipes
# ===========================================================================
class TestWorkflowSetIntegration:
    def test_from_cross_recipes_times_models(self):
        step_groups = [
            [StepDummy(columns=["day_of_week"])],
            [StepNormalize(), StepRange()],
        ]
        recipes = generate_recipe_combinations("sales ~ .", step_groups)
        assert len(recipes) == 2

        wf_set = WorkflowSet.from_cross(
            recipes=recipes,
            models=[linear_reg(), rand_forest(trees=50)],
        )
        # 2 recipes x 2 models = 4 workflows.
        assert len(wf_set.workflows) == 4

    def test_from_cross_param_combinations_to_workflows(self):
        """Param-combo recipes feed straight into WorkflowSet."""
        step_groups = [[StepPCA(num_comp=3), StepPCA(num_comp=5)]]
        recipes = generate_recipe_combinations("sales ~ .", step_groups)
        assert len(recipes) == 2

        wf_set = WorkflowSet.from_cross(
            recipes=recipes,
            models=[linear_reg()],
        )
        # 2 param-variant recipes x 1 model = 2 workflows.
        assert len(wf_set.workflows) == 2


# ===========================================================================
# 6. End-to-end: at least one generated recipe preps/bakes on real data
# ===========================================================================
class TestEndToEnd:
    def test_generated_recipes_prep_and_bake(self, sample_data):
        step_groups = [
            [StepDummy(columns=["day_of_week"])],
            [StepNormalize(), StepRange()],
        ]
        recipes = generate_recipe_combinations("sales ~ .", step_groups)
        assert len(recipes) == 2

        for name, recipe in recipes.items():
            prepped = recipe.prep(sample_data)
            baked = prepped.bake(sample_data)
            assert len(baked) == len(sample_data)
            # Dummy expands day_of_week -> more columns than the original 7.
            assert baked.shape[1] > sample_data.shape[1]

    def test_param_variant_recipe_preps_and_bakes(self, sample_data):
        """A PCA param-variant recipe runs end-to-end and the param survives."""
        step_groups = [
            [StepDummy(columns=["day_of_week"])],
            [StepNormalize()],
            [StepPCA(num_comp=2), StepPCA(num_comp=4)],
        ]
        recipes = generate_recipe_combinations("sales ~ .", step_groups)
        assert len(recipes) == 2

        # Pick the num_comp=2 variant and confirm it preps/bakes.
        target = next(r for r in recipes.values() if _pca_num_comps(r)[0] == 2)
        prepped = target.prep(sample_data)
        baked = prepped.bake(sample_data)
        assert len(baked) == len(sample_data)
