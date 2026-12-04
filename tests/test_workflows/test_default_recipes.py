"""
Tests for py_workflows.default_recipes: get_default_recipe() and
STARTER_MODEL_SETS / build_starter_model_set().
"""

import numpy as np
import pandas as pd
import pytest

from py_parsnip import (
    ModelSpec,
    arima_reg,
    boost_tree,
    decision_tree,
    exp_smoothing,
    linear_reg,
    naive_reg,
    nearest_neighbor,
    null_model,
)
from py_workflows.default_recipes import (
    DEFAULT_FAMILY,
    FAMILY_STEP_SUMMARY,
    MODEL_FAMILIES,
    STARTER_MODEL_SETS,
    build_starter_model_set,
    describe_default_recipe_steps,
    get_default_recipe,
    get_recipe_family,
)
from py_recipes.recipe import Recipe
from py_workflows import Workflow

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def reg_data():
    """Small tabular regression dataset: numeric + categorical predictors,
    with one injected NaN to exercise step_naomit."""
    np.random.seed(0)
    n = 60
    df = pd.DataFrame(
        {
            "y": np.random.normal(10, 3, n),
            "x1": np.random.normal(0, 1, n),
            "x2": np.random.normal(5, 2, n),
            "category": np.random.choice(["a", "b", "c"], n),
        }
    )
    df.loc[5, "x1"] = np.nan
    return df


@pytest.fixture
def ts_data():
    """Small univariate time series dataset for raw-path TS engines."""
    np.random.seed(0)
    n = 48
    dates = pd.date_range("2020-01-01", periods=n, freq="MS")
    trend = np.linspace(10, 40, n)
    noise = np.random.normal(0, 1.5, n)
    return pd.DataFrame({"date": dates, "value": trend + noise})


# ---------------------------------------------------------------------------
# get_recipe_family / describe_default_recipe_steps
# ---------------------------------------------------------------------------


class TestGetRecipeFamily:
    def test_linear_reg_is_scale_sensitive(self):
        assert get_recipe_family("linear_reg") == "scale_sensitive"

    def test_decision_tree_is_tree(self):
        assert get_recipe_family("decision_tree") == "tree"

    def test_boost_tree_is_tree(self):
        assert get_recipe_family("boost_tree") == "tree"

    def test_arima_reg_is_ts_raw(self):
        assert get_recipe_family("arima_reg") == "ts_raw"

    def test_exp_smoothing_is_ts_raw(self):
        assert get_recipe_family("exp_smoothing") == "ts_raw"

    def test_null_model_is_baseline(self):
        assert get_recipe_family("null_model") == "baseline"

    def test_naive_reg_is_baseline(self):
        assert get_recipe_family("naive_reg") == "baseline"

    def test_nearest_neighbor_is_scale_sensitive(self):
        assert get_recipe_family("nearest_neighbor") == "scale_sensitive"

    def test_unknown_model_type_falls_back_to_default_family(self):
        assert get_recipe_family("totally_made_up_model_xyz") == DEFAULT_FAMILY

    def test_every_family_has_a_step_summary(self):
        families = set(MODEL_FAMILIES.values()) | {DEFAULT_FAMILY}
        for family in families:
            assert family in FAMILY_STEP_SUMMARY
            assert len(FAMILY_STEP_SUMMARY[family]) >= 1


class TestDescribeDefaultRecipeSteps:
    def test_linear_reg_includes_normalize_and_dummy(self):
        steps = describe_default_recipe_steps("linear_reg")
        assert any("step_normalize" in s for s in steps)
        assert any("step_dummy" in s for s in steps)
        assert any("step_naomit" in s for s in steps)

    def test_decision_tree_has_no_normalize(self):
        steps = describe_default_recipe_steps("decision_tree")
        assert not any("step_normalize" in s for s in steps)
        assert any("step_dummy" in s for s in steps)
        assert any("step_naomit" in s for s in steps)

    def test_arima_reg_is_minimal(self):
        steps = describe_default_recipe_steps("arima_reg")
        assert steps == ["step_naomit()"]


# ---------------------------------------------------------------------------
# get_default_recipe: input validation
# ---------------------------------------------------------------------------


class TestGetDefaultRecipeValidation:
    def test_non_dataframe_raises_type_error(self):
        with pytest.raises(TypeError):
            get_default_recipe("linear_reg", data=[1, 2, 3], formula="y ~ x1")

    def test_bad_formula_raises_value_error(self, reg_data):
        with pytest.raises(ValueError):
            get_default_recipe("linear_reg", data=reg_data, formula="not_a_formula")

    def test_returns_recipe_instance(self, reg_data):
        rec = get_default_recipe("linear_reg", reg_data, "y ~ x1 + x2 + category")
        assert isinstance(rec, Recipe)


# ---------------------------------------------------------------------------
# get_default_recipe: scale_sensitive family (linear_reg, nearest_neighbor)
# ---------------------------------------------------------------------------


class TestScaleSensitiveFamilyRecipe:
    def test_linear_reg_recipe_preps_and_bakes(self, reg_data):
        rec = get_default_recipe("linear_reg", reg_data, "y ~ x1 + x2 + category")
        rec_fit = rec.prep(reg_data)
        baked = rec_fit.bake(reg_data)

        assert not baked.isna().any().any()
        assert len(baked) < len(reg_data)  # the injected NaN row was dropped
        assert not any(str(baked[c].dtype) in ("object", "category") for c in baked.columns)

        numeric_x1 = baked["x1"].to_numpy()
        assert abs(numeric_x1.mean()) < 1e-6
        assert abs(numeric_x1.std() - 1.0) < 1e-6

    def test_nearest_neighbor_recipe_preps_and_bakes(self, reg_data):
        rec = get_default_recipe("nearest_neighbor", reg_data, "y ~ x1 + x2 + category")
        baked = rec.prep(reg_data).bake(reg_data)
        assert not baked.isna().any().any()
        assert abs(baked["x2"].to_numpy().mean()) < 1e-6

    def test_linear_reg_recipe_runs_through_workflow(self, reg_data):
        rec = get_default_recipe("linear_reg", reg_data, "y ~ x1 + x2 + category")
        wf = Workflow().add_recipe(rec).add_model(linear_reg())
        wf_fit = wf.fit(reg_data)
        preds = wf_fit.predict(reg_data)
        assert len(preds) > 0


# ---------------------------------------------------------------------------
# get_default_recipe: tree family (decision_tree, boost_tree)
# ---------------------------------------------------------------------------


class TestTreeFamilyRecipe:
    def test_decision_tree_recipe_preps_and_bakes(self, reg_data):
        rec = get_default_recipe("decision_tree", reg_data, "y ~ x1 + x2 + category")
        baked = rec.prep(reg_data).bake(reg_data)

        assert not baked.isna().any().any()
        assert not any(str(baked[c].dtype) in ("object", "category") for c in baked.columns)
        # tree family does NOT normalize -- raw scale of x2 should survive
        assert baked["x2"].to_numpy().std() > 1.0

    def test_decision_tree_recipe_runs_through_workflow(self, reg_data):
        rec = get_default_recipe("decision_tree", reg_data, "y ~ x1 + x2 + category")
        wf = Workflow().add_recipe(rec).add_model(decision_tree())
        wf_fit = wf.fit(reg_data)
        preds = wf_fit.predict(reg_data)
        assert len(preds) > 0

    def test_boost_tree_recipe_runs_through_workflow(self, reg_data):
        rec = get_default_recipe("boost_tree", reg_data, "y ~ x1 + x2 + category")
        wf = Workflow().add_recipe(rec).add_model(boost_tree().set_mode("regression"))
        wf_fit = wf.fit(reg_data)
        preds = wf_fit.predict(reg_data)
        assert len(preds) > 0


# ---------------------------------------------------------------------------
# get_default_recipe: ts_raw family (arima_reg, exp_smoothing)
# ---------------------------------------------------------------------------


class TestTsRawFamilyRecipe:
    def test_arima_reg_recipe_preps_and_bakes(self, ts_data):
        rec = get_default_recipe("arima_reg", ts_data, "value ~ date")
        baked = rec.prep(ts_data).bake(ts_data)
        assert list(baked.columns) == list(ts_data.columns)
        assert not baked.isna().any().any()

    def test_arima_reg_recipe_runs_through_workflow(self, ts_data):
        rec = get_default_recipe("arima_reg", ts_data, "value ~ date")
        spec = arima_reg(non_seasonal_ar=1, non_seasonal_differences=1, non_seasonal_ma=0)
        wf = Workflow().add_recipe(rec).add_model(spec)
        wf_fit = wf.fit(ts_data)
        forecast = wf_fit.forecast(horizon=6)
        assert len(forecast) == 6

    def test_exp_smoothing_recipe_runs_through_workflow(self, ts_data):
        rec = get_default_recipe("exp_smoothing", ts_data, "value ~ date")
        spec = exp_smoothing(trend="additive")
        wf = Workflow().add_recipe(rec).add_model(spec)
        wf_fit = wf.fit(ts_data)
        forecast = wf_fit.forecast(horizon=6)
        assert len(forecast) == 6


# ---------------------------------------------------------------------------
# get_default_recipe: baseline family (null_model, naive_reg)
# ---------------------------------------------------------------------------


class TestBaselineFamilyRecipe:
    def test_null_model_recipe_runs_through_workflow(self, reg_data):
        rec = get_default_recipe("null_model", reg_data, "y ~ x1 + x2 + category")
        wf = Workflow().add_recipe(rec).add_model(null_model())
        wf_fit = wf.fit(reg_data)
        preds = wf_fit.predict(reg_data)
        assert len(preds) > 0

    def test_naive_reg_recipe_runs_through_workflow(self, ts_data):
        rec = get_default_recipe("naive_reg", ts_data, "value ~ date")
        wf = Workflow().add_recipe(rec).add_model(naive_reg())
        wf_fit = wf.fit(ts_data)
        preds = wf_fit.predict(ts_data)
        assert len(preds) == len(ts_data)


# ---------------------------------------------------------------------------
# STARTER_MODEL_SETS / build_starter_model_set
# ---------------------------------------------------------------------------


class TestStarterModelSets:
    def test_starter_model_sets_are_nonempty(self):
        assert len(STARTER_MODEL_SETS) >= 3
        for name, model_types in STARTER_MODEL_SETS.items():
            assert len(model_types) >= 2, name

    def test_build_quick_baseline(self):
        models = build_starter_model_set("quick_baseline")
        assert set(models.keys()) == set(STARTER_MODEL_SETS["quick_baseline"])
        for model_type, spec in models.items():
            assert isinstance(spec, ModelSpec)
            assert spec.model_type == model_type

    def test_build_non_recursive(self):
        models = build_starter_model_set("non_recursive")
        assert set(models.keys()) == {"exp_smoothing", "arima_reg", "boost_tree"}
        assert all(isinstance(v, ModelSpec) for v in models.values())

    def test_build_classical_ml(self):
        models = build_starter_model_set("classical_ml")
        assert "linear_reg" in models
        assert "rand_forest" in models
        assert all(isinstance(v, ModelSpec) for v in models.values())

    def test_unknown_starter_set_raises(self):
        with pytest.raises(ValueError):
            build_starter_model_set("not_a_real_starter_set")

    def test_overrides_are_applied(self):
        models = build_starter_model_set(
            "classical_ml", overrides={"linear_reg": {"engine": "statsmodels"}}
        )
        assert models["linear_reg"].engine == "statsmodels"
        # Untouched models keep their factory defaults.
        assert models["decision_tree"].engine == "sklearn"

    def test_starter_set_feeds_workflowset_from_cross(self, ts_data):
        from py_workflowsets import WorkflowSet

        models = build_starter_model_set("quick_baseline")
        wf_set = WorkflowSet.from_cross(formulas=["value ~ date"], models=models)

        assert len(wf_set.workflows) == len(models)
        for wf in wf_set.workflows.values():
            wf_fit = wf.fit(ts_data)
            preds = wf_fit.predict(ts_data)
            assert len(preds) == len(ts_data)
