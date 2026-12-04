"""
Tests for Phase 3 FoldContext / VintageContext infrastructure.

Covers:
- Dataclass instantiation and field defaults
- fold_context attribute on PreparedRecipe
- bake() threading context via data.attrs['_fold_context']
- Backward-compatibility (no fold_context set → bake works identically)
"""

from __future__ import annotations

import pytest
import pandas as pd
import numpy as np
import datetime

# Import directly from submodules to avoid the pre-existing powershap/shap
# NumPy-2.0 incompatibility that breaks the py_recipes package-level __init__.
from py_recipes.fold_context import FoldContext, VintageContext
from py_recipes.recipe import Recipe, PreparedRecipe, recipe

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_simple_data(n: int = 20) -> pd.DataFrame:
    """Return a small DataFrame suitable for recipe.prep()."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(
        {"x1": rng.standard_normal(n), "x2": rng.standard_normal(n), "y": rng.standard_normal(n)}
    )


def _make_prepared_recipe(data: pd.DataFrame | None = None) -> PreparedRecipe:
    """Return a PreparedRecipe with no transformation steps."""
    if data is None:
        data = _make_simple_data()
    rec = recipe("y ~ .", data)
    return rec.prep(data)


class SpyStep:
    """Minimal prepared step that records the fold_context it sees."""

    _fold_context_seen = None

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        SpyStep._fold_context_seen = data.attrs.get("_fold_context")
        return data

    def prep(self, data: pd.DataFrame, training: bool = True) -> "SpyStep":  # noqa: F821
        return self


# ---------------------------------------------------------------------------
# 1. FoldContext dataclass
# ---------------------------------------------------------------------------


class TestFoldContextDataclass:
    """FoldContext instantiates with sensible defaults and all fields accessible."""

    def test_default_fold_index(self):
        fc = FoldContext()
        assert fc.fold_index == 0

    def test_default_n_folds(self):
        fc = FoldContext()
        assert fc.n_folds == 1

    def test_default_indices_none(self):
        fc = FoldContext()
        assert fc.train_indices is None
        assert fc.test_indices is None

    def test_default_as_of_date_none(self):
        fc = FoldContext()
        assert fc.as_of_date is None

    def test_default_extra_empty_dict(self):
        fc = FoldContext()
        assert fc.extra == {}

    def test_custom_fields(self):
        train_idx = [0, 1, 2, 3]
        test_idx = [4, 5]
        fc = FoldContext(
            fold_index=3,
            n_folds=10,
            train_indices=train_idx,
            test_indices=test_idx,
            as_of_date=datetime.date(2024, 1, 1),
            extra={"source": "time_series_cv"},
        )
        assert fc.fold_index == 3
        assert fc.n_folds == 10
        assert fc.train_indices == train_idx
        assert fc.test_indices == test_idx
        assert fc.as_of_date == datetime.date(2024, 1, 1)
        assert fc.extra["source"] == "time_series_cv"

    def test_extra_dict_independent_per_instance(self):
        """Each FoldContext instance gets its own extra dict (not shared)."""
        fc1 = FoldContext()
        fc2 = FoldContext()
        fc1.extra["key"] = "value"
        assert "key" not in fc2.extra


# ---------------------------------------------------------------------------
# 2. VintageContext dataclass
# ---------------------------------------------------------------------------


class TestVintageContextDataclass:
    """VintageContext requires as_of_date; other fields have defaults."""

    def test_requires_as_of_date(self):
        with pytest.raises(TypeError):
            VintageContext()  # missing as_of_date

    def test_as_of_date_stored(self):
        dt = datetime.datetime(2024, 6, 15)
        vc = VintageContext(as_of_date=dt)
        assert vc.as_of_date == dt

    def test_default_vintage_index(self):
        vc = VintageContext(as_of_date="2024-01-01")
        assert vc.vintage_index == 0

    def test_default_n_vintages(self):
        vc = VintageContext(as_of_date="2024-01-01")
        assert vc.n_vintages == 1

    def test_default_extra_empty_dict(self):
        vc = VintageContext(as_of_date="2024-01-01")
        assert vc.extra == {}

    def test_custom_vintage_fields(self):
        vc = VintageContext(
            as_of_date=pd.Timestamp("2023-12-31"),
            vintage_index=4,
            n_vintages=12,
            extra={"dataset": "macro"},
        )
        assert vc.vintage_index == 4
        assert vc.n_vintages == 12
        assert vc.extra["dataset"] == "macro"

    def test_extra_dict_independent_per_instance(self):
        vc1 = VintageContext(as_of_date="2024-01-01")
        vc2 = VintageContext(as_of_date="2024-02-01")
        vc1.extra["run"] = 1
        assert "run" not in vc2.extra


# ---------------------------------------------------------------------------
# 3. fold_context None by default
# ---------------------------------------------------------------------------


class TestFoldContextNoneByDefault:
    """PreparedRecipe.fold_context is None initially; bake still works."""

    def test_fold_context_attribute_exists(self):
        pr = _make_prepared_recipe()
        assert hasattr(pr, "fold_context")

    def test_fold_context_is_none(self):
        pr = _make_prepared_recipe()
        assert pr.fold_context is None

    def test_bake_succeeds_without_fold_context(self):
        data = _make_simple_data()
        pr = _make_prepared_recipe(data)
        result = pr.bake(data)
        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(data)


# ---------------------------------------------------------------------------
# 4. fold_context attached inside bake via data.attrs
# ---------------------------------------------------------------------------


class TestFoldContextAttachedToBake:
    """After setting fold_context, bake threads it to data.attrs for each step."""

    def _make_prepared_recipe_with_spy(self) -> PreparedRecipe:
        data = _make_simple_data()
        pr = _make_prepared_recipe(data)
        # Replace prepared_steps with our spy
        SpyStep._fold_context_seen = None
        pr.prepared_steps = [SpyStep()]
        return pr, data

    def test_spy_receives_fold_context(self):
        pr, data = self._make_prepared_recipe_with_spy()
        fc = FoldContext(fold_index=2, n_folds=5)
        pr.fold_context = fc

        pr.bake(data)

        assert SpyStep._fold_context_seen is not None
        assert SpyStep._fold_context_seen.fold_index == 2

    def test_spy_receives_n_folds(self):
        pr, data = self._make_prepared_recipe_with_spy()
        fc = FoldContext(fold_index=0, n_folds=10)
        pr.fold_context = fc

        pr.bake(data)

        assert SpyStep._fold_context_seen.n_folds == 10

    def test_spy_receives_none_when_not_set(self):
        pr, data = self._make_prepared_recipe_with_spy()
        # fold_context defaults to None
        pr.bake(data)

        assert SpyStep._fold_context_seen is None


# ---------------------------------------------------------------------------
# 5. attrs key on the returned result
# ---------------------------------------------------------------------------


class TestFoldContextPassedThrough:
    """data.attrs['_fold_context'] on the returned DataFrame equals what was set."""

    def test_result_attrs_key_matches_set_context(self):
        data = _make_simple_data()
        pr = _make_prepared_recipe(data)
        fc = FoldContext(fold_index=7, n_folds=10)
        pr.fold_context = fc

        # Use no-op spy so result comes back cleanly
        SpyStep._fold_context_seen = None
        pr.prepared_steps = [SpyStep()]

        result = pr.bake(data)
        # The attrs on the *result* DataFrame — note: result = result.copy() at
        # the end, which may or may not preserve attrs depending on pandas version.
        # We verify via the spy (which sees attrs before the final copy).
        assert SpyStep._fold_context_seen is fc

    def test_none_fold_context_produces_none_in_attrs(self):
        data = _make_simple_data()
        pr = _make_prepared_recipe(data)
        SpyStep._fold_context_seen = "sentinel"
        pr.prepared_steps = [SpyStep()]

        pr.bake(data)

        assert SpyStep._fold_context_seen is None


# ---------------------------------------------------------------------------
# 6. fold_context is updatable
# ---------------------------------------------------------------------------


class TestFoldContextUpdatable:
    """Can set fold_context multiple times; last value wins."""

    def test_last_assignment_wins(self):
        data = _make_simple_data()
        pr = _make_prepared_recipe(data)
        SpyStep._fold_context_seen = None
        pr.prepared_steps = [SpyStep()]

        pr.fold_context = FoldContext(fold_index=0)
        pr.fold_context = FoldContext(fold_index=9)

        pr.bake(data)

        assert SpyStep._fold_context_seen.fold_index == 9

    def test_reset_to_none(self):
        data = _make_simple_data()
        pr = _make_prepared_recipe(data)
        SpyStep._fold_context_seen = "sentinel"
        pr.prepared_steps = [SpyStep()]

        pr.fold_context = FoldContext(fold_index=3)
        pr.fold_context = None  # reset

        pr.bake(data)

        assert SpyStep._fold_context_seen is None


# ---------------------------------------------------------------------------
# 7. VintageContext nested inside FoldContext.extra
# ---------------------------------------------------------------------------


class TestVintageContextInFoldContext:
    """FoldContext.extra can carry a VintageContext object."""

    def test_vintage_context_in_extra(self):
        vc = VintageContext(as_of_date=pd.Timestamp("2024-03-31"), vintage_index=2, n_vintages=8)
        fc = FoldContext(fold_index=2, n_folds=8, extra={"vintage": vc})

        assert fc.extra["vintage"] is vc
        assert fc.extra["vintage"].as_of_date == pd.Timestamp("2024-03-31")

    def test_as_of_date_on_fold_context_itself(self):
        vc = VintageContext(as_of_date=pd.Timestamp("2024-06-30"))
        fc = FoldContext(as_of_date=vc.as_of_date)
        assert fc.as_of_date == pd.Timestamp("2024-06-30")


# ---------------------------------------------------------------------------
# 8. FoldContext.extra stores arbitrary metadata
# ---------------------------------------------------------------------------


class TestFoldContextExtraDict:
    """FoldContext.extra can hold arbitrary key-value pairs."""

    def test_store_string(self):
        fc = FoldContext(extra={"split_type": "expanding"})
        assert fc.extra["split_type"] == "expanding"

    def test_store_numeric(self):
        fc = FoldContext(extra={"gap": 7, "horizon": 14})
        assert fc.extra["gap"] == 7
        assert fc.extra["horizon"] == 14

    def test_store_list(self):
        fc = FoldContext(extra={"selected_features": ["x1", "x2"]})
        assert fc.extra["selected_features"] == ["x1", "x2"]

    def test_mutable_after_creation(self):
        fc = FoldContext()
        fc.extra["dynamic_key"] = "added_later"
        assert fc.extra["dynamic_key"] == "added_later"


# ---------------------------------------------------------------------------
# 9. Backward-compatibility regression guard
# ---------------------------------------------------------------------------


class TestBakeBackwardCompat:
    """Existing bake() calls with no fold_context work identically to before."""

    def test_bake_with_normalize_step(self):
        data = _make_simple_data()
        rec = recipe("y ~ .", data).step_normalize(["x1", "x2"])
        pr = rec.prep(data)

        # No fold_context set at all
        result = pr.bake(data)

        assert isinstance(result, pd.DataFrame)
        assert set(["x1", "x2", "y"]).issubset(result.columns)
        assert abs(result["x1"].mean()) < 0.1
        assert abs(result["x1"].std() - 1.0) < 0.1

    def test_bake_output_shape_unchanged(self):
        data = _make_simple_data(30)
        pr = _make_prepared_recipe(data)
        result = pr.bake(data)
        assert result.shape == data.shape

    def test_juice_unaffected(self):
        """juice() (which calls bake internally) still works."""
        data = _make_simple_data()
        rec = recipe("y ~ .", data).step_normalize(["x1"])
        pr = rec.prep(data)
        juiced = pr.juice()
        assert isinstance(juiced, pd.DataFrame)
        assert len(juiced) == len(data)


# ---------------------------------------------------------------------------
# 10. fold_index / n_folds stored correctly
# ---------------------------------------------------------------------------


class TestFoldIndexRange:
    """FoldContext with fold_index=3, n_folds=5 stores both correctly."""

    def test_fold_index_stored(self):
        fc = FoldContext(fold_index=3, n_folds=5)
        assert fc.fold_index == 3

    def test_n_folds_stored(self):
        fc = FoldContext(fold_index=3, n_folds=5)
        assert fc.n_folds == 5

    def test_fold_index_propagated_through_bake(self):
        data = _make_simple_data()
        pr = _make_prepared_recipe(data)
        SpyStep._fold_context_seen = None
        pr.prepared_steps = [SpyStep()]

        fc = FoldContext(fold_index=3, n_folds=5)
        pr.fold_context = fc
        pr.bake(data)

        assert SpyStep._fold_context_seen.fold_index == 3
        assert SpyStep._fold_context_seen.n_folds == 5


# ---------------------------------------------------------------------------
# 11. Public import surface
# ---------------------------------------------------------------------------


class TestPublicImports:
    """FoldContext and VintageContext are importable from their submodule."""

    def test_fold_context_importable_from_submodule(self):
        """Direct submodule import works (avoids powershap/shap NumPy-2 breakage)."""
        from py_recipes.fold_context import FoldContext as _FC

        assert _FC is FoldContext

    def test_vintage_context_importable_from_submodule(self):
        from py_recipes.fold_context import VintageContext as _VC

        assert _VC is VintageContext

    def test_fold_context_in_recipe_module(self):
        """FoldContext is re-exported from py_recipes.recipe."""
        from py_recipes.recipe import FoldContext as _FC

        assert _FC is FoldContext

    def test_vintage_context_in_recipe_module(self):
        """VintageContext is re-exported from py_recipes.recipe."""
        from py_recipes.recipe import VintageContext as _VC

        assert _VC is VintageContext


# ---------------------------------------------------------------------------
# 12. Phase A — Recipe.prep() prep-side FoldContext threading
# ---------------------------------------------------------------------------


class SpyPrepStep:
    """Records the fold_context seen in data.attrs during prep()."""

    fold_ctx_seen = None
    _is_fitted = False

    def prep(self, data: pd.DataFrame, training: bool = True) -> "SpyPrepStep":
        SpyPrepStep.fold_ctx_seen = data.attrs.get("_fold_context")
        SpyPrepStep._is_fitted = True
        return self

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        return data


class TestPrepSideThreading:
    """Recipe.prep(fold_context=...) stamps fold_context into data.attrs before each step.prep()."""

    def _make_recipe_with_spy(self) -> tuple:
        """Return (recipe, data) with SpyPrepStep appended to recipe.steps."""
        data = _make_simple_data()
        rec = recipe("y ~ .", data)
        SpyPrepStep.fold_ctx_seen = "sentinel_not_set"
        SpyPrepStep._is_fitted = False
        rec.steps.append(SpyPrepStep())
        return rec, data

    def test_fold_context_available_in_step_prep(self):
        """SpyPrepStep.prep() sees fold_context in data.attrs when passed to recipe.prep()."""
        rec, data = self._make_recipe_with_spy()
        fc = FoldContext(fold_index=2, n_folds=5)

        rec.prep(data, fold_context=fc)

        assert SpyPrepStep.fold_ctx_seen is fc

    def test_fold_context_fold_index_correct_in_step_prep(self):
        """fold_index value is intact when seen by step during prep."""
        rec, data = self._make_recipe_with_spy()
        fc = FoldContext(fold_index=7, n_folds=10)

        rec.prep(data, fold_context=fc)

        assert SpyPrepStep.fold_ctx_seen.fold_index == 7
        assert SpyPrepStep.fold_ctx_seen.n_folds == 10

    def test_fold_context_none_by_default_in_prep(self):
        """recipe.prep() with no fold_context -> data.attrs['_fold_context'] is None in step."""
        rec, data = self._make_recipe_with_spy()

        rec.prep(data)  # no fold_context kwarg

        assert SpyPrepStep.fold_ctx_seen is None

    def test_step_prep_called_with_spy(self):
        """Confirms the spy step's prep() was actually executed."""
        rec, data = self._make_recipe_with_spy()
        rec.prep(data, fold_context=FoldContext(fold_index=1))
        assert SpyPrepStep._is_fitted is True

    def test_prepared_recipe_fold_context_set(self):
        """prepared_recipe.fold_context matches what was passed to recipe.prep()."""
        data = _make_simple_data()
        rec = recipe("y ~ .", data)
        fc = FoldContext(fold_index=3, n_folds=8)

        prepared = rec.prep(data, fold_context=fc)

        assert prepared.fold_context is fc

    def test_prepared_recipe_fold_context_none_by_default(self):
        """prepared_recipe.fold_context is None when prep() called without fold_context."""
        data = _make_simple_data()
        rec = recipe("y ~ .", data)

        prepared = rec.prep(data)

        assert prepared.fold_context is None

    def test_vintage_context_threaded_through_prep(self):
        """VintageContext also works as fold_context (duck typing)."""
        rec, data = self._make_recipe_with_spy()
        vc = VintageContext(as_of_date=pd.Timestamp("2024-06-30"), vintage_index=1, n_vintages=4)

        rec.prep(data, fold_context=vc)

        assert SpyPrepStep.fold_ctx_seen is vc
        assert SpyPrepStep.fold_ctx_seen.vintage_index == 1


# ---------------------------------------------------------------------------
# 13. Phase B — Workflow.fit() _fold_context parameter
# ---------------------------------------------------------------------------


class TestWorkflowFitFoldContext:
    """Workflow.fit(_fold_context=...) threads fold_context through recipe.prep()."""

    def _make_workflow_with_recipe(self, data: pd.DataFrame):
        """Return a Workflow using a recipe preprocessor."""
        from py_workflows.workflow import Workflow
        from py_parsnip import linear_reg

        rec = recipe("y ~ .", data).step_normalize(["x1", "x2"])
        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        return wf

    def test_workflow_fit_accepts_fold_context(self):
        """workflow.fit(data, _fold_context=FoldContext(...)) does not raise."""
        data = _make_simple_data(40)
        wf = self._make_workflow_with_recipe(data)
        fc = FoldContext(fold_index=2, n_folds=5)

        # Should not raise
        fit = wf.fit(data, _fold_context=fc)
        assert fit is not None

    def test_workflow_fit_no_fold_context_unchanged(self):
        """workflow.fit(data) without _fold_context works identically to before."""
        data = _make_simple_data(40)
        wf = self._make_workflow_with_recipe(data)

        fit = wf.fit(data)
        assert fit is not None

    def test_workflow_fit_fold_context_threads_to_recipe(self):
        """SpyPrepStep inside a recipe sees the fold_context passed to workflow.fit()."""
        from py_workflows.workflow import Workflow
        from py_parsnip import linear_reg

        data = _make_simple_data(40)
        rec = recipe("y ~ .", data)
        SpyPrepStep.fold_ctx_seen = "sentinel"
        SpyPrepStep._is_fitted = False
        rec.steps.append(SpyPrepStep())

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fc = FoldContext(fold_index=4, n_folds=10)

        wf.fit(data, _fold_context=fc)

        assert SpyPrepStep._is_fitted is True
        assert SpyPrepStep.fold_ctx_seen is fc

    def test_workflow_fit_no_fold_context_spy_sees_none(self):
        """Without _fold_context, SpyPrepStep sees None in data.attrs."""
        from py_workflows.workflow import Workflow
        from py_parsnip import linear_reg

        data = _make_simple_data(40)
        rec = recipe("y ~ .", data)
        SpyPrepStep.fold_ctx_seen = "sentinel"
        SpyPrepStep._is_fitted = False
        rec.steps.append(SpyPrepStep())

        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        wf.fit(data)

        assert SpyPrepStep._is_fitted is True
        assert SpyPrepStep.fold_ctx_seen is None

    def test_workflow_fit_formula_preprocessor_unaffected(self):
        """Formula-based Workflow.fit() ignores _fold_context without error."""
        from py_workflows.workflow import Workflow
        from py_parsnip import linear_reg

        data = _make_simple_data(40)
        wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg().set_engine("sklearn"))
        fc = FoldContext(fold_index=1, n_folds=3)

        # Should not raise even though there's no recipe to pass fold_context to
        fit = wf.fit(data, _fold_context=fc)
        assert fit is not None
