"""
Integration tests for step_select_genetic_algorithm within Workflow,
WorkflowSet, fit_nested(), and fit_global() pipelines.

Tests use small synthetic datasets and low GA settings for speed.

BUGS FOUND:
-----------
BUG-1: StepSelectGeneticAlgorithm is missing from supervised_step_types
       in Workflow._recipe_requires_outcome() (py_workflows/workflow.py:216).
       This causes fit_nested() to drop the outcome column before prepping
       the recipe, breaking GA feature selection. Affects BOTH per_group_prep
       True and False because the global recipe prep path (line 922) also
       checks _recipe_requires_outcome() and drops outcome when it returns
       False.
       FIX: Add 'StepSelectGeneticAlgorithm' to supervised_step_types set
       at py_workflows/workflow.py:216.

BUG-2: MappingProxyType on ModelSpec.args prevents pickle serialization
       of fitted WorkflowFit objects containing GA steps (or any ModelSpec).
       Error: TypeError: cannot pickle 'mappingproxy' object.
       This breaks parallel execution via loky backend.
       FIX: Add __reduce__ or __getstate__/__setstate__ to ModelSpec that
       converts MappingProxyType back to dict for pickling.

BUG-3: bake() in StepSelectGeneticAlgorithm drops ALL non-selected columns
       including datetime, group, and ID columns that downstream pipeline
       steps need (py_recipes/steps/genetic_selection.py:1297).
       FIX: Preserve non-numeric columns (datetime, categorical, string)
       through bake, or at minimum preserve columns not in the candidate
       set that were not considered for selection.
"""

import pytest
import pickle
import numpy as np
import pandas as pd

from py_recipes.recipe import recipe
from py_parsnip import linear_reg, rand_forest
from py_workflows import workflow
from py_workflowsets import WorkflowSet
from py_rsample import vfold_cv
from py_yardstick import metric_set, rmse, mae

pytestmark = pytest.mark.slow


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def regression_data():
    """Small regression dataset with informative + noise features."""
    rng = np.random.default_rng(42)
    n = 80

    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)  # noise
    x4 = rng.standard_normal(n)  # noise
    x5 = rng.standard_normal(n)  # noise

    y = 3.0 * x1 + 2.0 * x2 + rng.standard_normal(n) * 0.3

    return pd.DataFrame(
        {
            "y": y,
            "x1": x1,
            "x2": x2,
            "x3": x3,
            "x4": x4,
            "x5": x5,
        }
    )


@pytest.fixture
def grouped_data():
    """Small grouped regression dataset with 2 groups."""
    rng = np.random.default_rng(123)
    frames = []
    for grp in ["A", "B"]:
        n = 50
        x1 = rng.standard_normal(n)
        x2 = rng.standard_normal(n)
        x3 = rng.standard_normal(n)  # noise
        x4 = rng.standard_normal(n)  # noise
        if grp == "A":
            y = 2.0 * x1 + 1.0 * x2 + rng.standard_normal(n) * 0.3
        else:
            y = 0.5 * x1 + 3.0 * x2 + rng.standard_normal(n) * 0.3
        df = pd.DataFrame(
            {
                "group": grp,
                "y": y,
                "x1": x1,
                "x2": x2,
                "x3": x3,
                "x4": x4,
            }
        )
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# GA settings kept small for fast tests
GA_KWARGS = dict(
    population_size=8,
    generations=3,
    cv_folds=2,
    cv_type="kfold",
    random_state=42,
    convergence_patience=3,
)


def _get_ga_step(fitted_workflow_fit):
    """Extract the GA step from a fitted WorkflowFit's prepared recipe."""
    prepared = fitted_workflow_fit.pre  # WorkflowFit.pre = PreparedRecipe
    for step in prepared.prepared_steps:
        if hasattr(step, "_selected_features") and step._selected_features:
            return step
    return None


# ---------------------------------------------------------------------------
# Test 1: Recipe + Workflow basic fit / predict
# ---------------------------------------------------------------------------


class TestGeneticWorkflowFitPredict:
    """GA selection in recipe -> Workflow -> fit -> predict works end-to-end."""

    def test_basic_fit_predict(self, regression_data):
        """Workflow with GA recipe step fits and produces valid predictions."""
        rec = recipe(regression_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fitted = wf.fit(regression_data)
        preds = fitted.predict(regression_data)

        assert ".pred" in preds.columns
        assert len(preds) == len(regression_data)
        assert preds[".pred"].notna().all()

    def test_selected_features_are_subset(self, regression_data):
        """GA selects a subset of original predictors."""
        rec = recipe(regression_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fitted = wf.fit(regression_data)

        ga_step = _get_ga_step(fitted)
        assert ga_step is not None, "GA step should be in prepared recipe"

        selected = ga_step._selected_features
        all_predictors = ["x1", "x2", "x3", "x4", "x5"]
        assert len(selected) > 0
        assert len(selected) <= len(all_predictors)
        assert all(f in all_predictors for f in selected)

    def test_predictions_are_numeric(self, regression_data):
        """Predictions from GA-selected workflow are numeric (not NaN/Inf)."""
        rec = recipe(regression_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fitted = wf.fit(regression_data)
        preds = fitted.predict(regression_data)

        assert np.isfinite(preds[".pred"].values).all()


# ---------------------------------------------------------------------------
# Test 2: WorkflowSet with multiple recipes / models
# ---------------------------------------------------------------------------


class TestGeneticWorkflowSetFitResamples:
    """GA selection recipe works within WorkflowSet.from_cross() + fit_resamples()."""

    def test_workflowset_with_ga_recipe(self, regression_data):
        """WorkflowSet correctly runs GA recipe across resamples."""
        rec_ga = recipe(regression_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        rec_plain = recipe(regression_data, "y ~ .")

        ws = WorkflowSet.from_cross(
            recipes={"ga": rec_ga, "plain": rec_plain},
            models={"lr": linear_reg().set_engine("sklearn")},
        )

        cv = vfold_cv(regression_data, v=2, seed=42)
        metrics = metric_set(rmse)

        results = ws.fit_resamples(cv, metrics=metrics, verbose=False)

        metrics_df = results.collect_metrics()
        assert len(metrics_df) > 0, "Should have metric results"

        wf_ids = metrics_df["wflow_id"].unique()
        assert len(wf_ids) == 2, f"Expected 2 workflow IDs, got {wf_ids}"


# ---------------------------------------------------------------------------
# Test 3: fit_nested (per-group modeling)
# ---------------------------------------------------------------------------


class TestGeneticFitNested:
    """GA selection works with fit_nested().

    NOTE: BUG-1 means ALL fit_nested() calls with GA recipe fail because
    _recipe_requires_outcome() does not recognize StepSelectGeneticAlgorithm
    as supervised, so outcome is dropped before recipe prep.
    """

    def test_fit_nested_shared_prep(self, grouped_data):
        """fit_nested with per_group_prep=False (shared prep) produces valid predictions."""
        rec = recipe(grouped_data.drop(columns=["group"]), "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        nested_fit = wf.fit_nested(grouped_data, group_col="group", per_group_prep=False)

        preds = nested_fit.predict(grouped_data)

        assert ".pred" in preds.columns
        assert len(preds) == len(grouped_data)
        assert preds[".pred"].notna().all()

    def test_fit_nested_each_group_has_model(self, grouped_data):
        """Each group gets its own fitted model."""
        rec = recipe(grouped_data.drop(columns=["group"]), "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        nested_fit = wf.fit_nested(grouped_data, group_col="group", per_group_prep=False)

        groups = grouped_data["group"].unique()
        assert len(nested_fit.group_fits) == len(groups)
        for grp in groups:
            assert grp in nested_fit.group_fits

    def test_fit_nested_per_group_prep(self, grouped_data):
        """fit_nested with per_group_prep=True."""
        rec = recipe(grouped_data.drop(columns=["group"]), "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        nested_fit = wf.fit_nested(grouped_data, group_col="group", per_group_prep=True)
        preds = nested_fit.predict(grouped_data)
        assert ".pred" in preds.columns


# ---------------------------------------------------------------------------
# Test 4: fit_global
# ---------------------------------------------------------------------------


class TestGeneticFitGlobal:
    """GA selection works with fit_global() using single feature set."""

    def test_fit_global_basic(self, grouped_data):
        """fit_global with GA recipe fits one model across all groups."""
        rec = recipe(grouped_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        global_fit = wf.fit_global(grouped_data, group_col="group")

        preds = global_fit.predict(grouped_data)

        assert ".pred" in preds.columns
        assert len(preds) == len(grouped_data)
        assert preds[".pred"].notna().all()


# ---------------------------------------------------------------------------
# Test 5: per_group_prep True vs False
# ---------------------------------------------------------------------------


class TestGeneticPerGroupPrep:
    """per_group_prep=True vs False - both blocked by BUG-1."""

    def test_per_group_prep_false(self, grouped_data):
        """per_group_prep=False: shared feature selection across all groups."""
        rec = recipe(grouped_data.drop(columns=["group"]), "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        nested_fit = wf.fit_nested(grouped_data, group_col="group", per_group_prep=False)

        preds = nested_fit.predict(grouped_data)
        assert ".pred" in preds.columns
        assert len(preds) == len(grouped_data)

    def test_per_group_prep_true(self, grouped_data):
        """per_group_prep=True: each group gets own feature selection."""
        rec = recipe(grouped_data.drop(columns=["group"]), "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        nested_fit = wf.fit_nested(grouped_data, group_col="group", per_group_prep=True)

        preds = nested_fit.predict(grouped_data)
        assert ".pred" in preds.columns
        assert len(preds) == len(grouped_data)


# ---------------------------------------------------------------------------
# Test 6: Pickle serialization (needed for loky parallel backend)
# ---------------------------------------------------------------------------


class TestGeneticWorkflowSerialization:
    """Fitted workflow with GA selection can be pickled (required for parallel)."""

    def test_pickle_roundtrip(self, regression_data):
        """XFAIL: Pickle fails due to MappingProxyType on ModelSpec.args."""
        rec = recipe(regression_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fitted = wf.fit(regression_data)

        serialized = pickle.dumps(fitted)
        restored = pickle.loads(serialized)

        preds_original = fitted.predict(regression_data)
        preds_restored = restored.predict(regression_data)

        pd.testing.assert_frame_equal(preds_original, preds_restored)


# ---------------------------------------------------------------------------
# Test 7: Recipe chaining - GA with other steps
# ---------------------------------------------------------------------------


class TestGeneticWithOtherSteps:
    """GA selection works chained with normalize and other steps."""

    def test_normalize_then_ga(self, regression_data):
        """step_normalize -> step_select_genetic_algorithm -> fit works."""
        rec = (
            recipe(regression_data, "y ~ .")
            .step_normalize(columns=["x1", "x2", "x3", "x4", "x5"])
            .step_select_genetic_algorithm(
                outcome="y",
                model=linear_reg(),
                metric="rmse",
                **GA_KWARGS,
            )
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fitted = wf.fit(regression_data)
        preds = fitted.predict(regression_data)

        assert ".pred" in preds.columns
        assert len(preds) == len(regression_data)
        assert preds[".pred"].notna().all()

    def test_ga_with_top_n(self, regression_data):
        """GA with top_n constraint selects exactly N features."""
        rec = recipe(regression_data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            top_n=2,
            **GA_KWARGS,
        )

        wf = workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        fitted = wf.fit(regression_data)

        ga_step = _get_ga_step(fitted)
        assert ga_step is not None
        assert len(ga_step._selected_features) == 2

        preds = fitted.predict(regression_data)
        assert ".pred" in preds.columns


# ---------------------------------------------------------------------------
# Test 8: bake() column preservation (BUG-3)
# ---------------------------------------------------------------------------


class TestGeneticBakeColumnPreservation:
    """Verify that bake() drops non-selected columns (BUG-3)."""

    def test_bake_drops_datetime_column(self):
        """BUG-3: bake() drops datetime columns needed by time series pipelines."""
        rng = np.random.default_rng(42)
        n = 80
        data = pd.DataFrame(
            {
                "date": pd.date_range("2020-01-01", periods=n, freq="D"),
                "y": rng.standard_normal(n),
                "x1": rng.standard_normal(n),
                "x2": rng.standard_normal(n),
                "x3": rng.standard_normal(n),
            }
        )

        rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        prepped = rec.prep(data)
        baked = prepped.bake(data)

        # BUG-3 fixed: bake() now preserves non-candidate columns like datetime
        assert "date" in baked.columns

    def test_bake_drops_string_id_column(self):
        """BUG-3: bake() drops string ID columns."""
        rng = np.random.default_rng(42)
        n = 80
        data = pd.DataFrame(
            {
                "item_id": [f"item_{i}" for i in range(n)],
                "y": rng.standard_normal(n),
                "x1": rng.standard_normal(n),
                "x2": rng.standard_normal(n),
            }
        )

        rec = recipe(data, "y ~ .").step_select_genetic_algorithm(
            outcome="y",
            model=linear_reg(),
            metric="rmse",
            **GA_KWARGS,
        )

        prepped = rec.prep(data)
        baked = prepped.bake(data)

        # BUG-3 fixed: bake() now preserves non-candidate columns like string IDs
        assert "item_id" in baked.columns
