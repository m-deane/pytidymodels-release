"""
auto_ml(): generated recipes model the ``outcome=`` column, and the default
cross-validation is reproducible (issue #548).
"""

import inspect
import warnings

import numpy as np
import pandas as pd
import pytest

from py_rsample import vfold_cv
from py_workflowsets import auto_ml
from py_workflowsets.auto_ml import _build_recipes


@pytest.fixture
def revenue_data():
    """Outcome is neither the first numeric column nor a conventional name."""
    rng = np.random.default_rng(0)
    n = 200
    df = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    df["revenue"] = 3 + 2 * df.x1 - df.x2 + rng.normal(0, 0.5, n)
    return df


def _run(df, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = auto_ml(df, outcome="revenue", preset="quick", verbose=False, n_jobs=1, **kwargs)
    return res, [str(w.message) for w in caught]


class TestGeneratedRecipesModelTheOutcome:
    def test_no_outcome_auto_detection_warning(self, revenue_data):
        _, messages = _run(revenue_data, cv=vfold_cv(revenue_data, v=3, seed=1))
        bad = [m for m in messages if "Auto-detected" in m or "without a known outcome column" in m]
        assert bad == []

    def test_every_recipe_workflow_predicts_the_outcome(self, revenue_data):
        res, _ = _run(revenue_data, cv=vfold_cv(revenue_data, v=3, seed=1))
        recipe_ids = [w for w in res.workflow_set.workflows if w.startswith("basic_")]
        assert len(recipe_ids) == 3
        for wflow_id in recipe_ids:
            fit = res.workflow_set.workflows[wflow_id].fit(revenue_data)
            pred = fit.predict(revenue_data)[".pred"].to_numpy()
            # A model of x1 has mean ~0; a model of revenue has mean ~3.
            assert abs(pred.mean() - revenue_data["revenue"].mean()) < 0.2, wflow_id
            r_out = np.corrcoef(pred, revenue_data["revenue"])[0, 1]
            r_x1 = np.corrcoef(pred, revenue_data["x1"])[0, 1]
            assert r_out > 0.95, wflow_id
            assert r_out > r_x1, wflow_id

    def test_winner_predicts_the_outcome_and_scores_on_it(self, revenue_data):
        res, _ = _run(revenue_data, cv=vfold_cv(revenue_data, v=3, seed=1))
        lb = res.leaderboard()
        pred = res.predict(revenue_data)[".pred"].to_numpy()
        r_out = np.corrcoef(pred, revenue_data["revenue"])[0, 1]
        r_x1 = np.corrcoef(pred, revenue_data["x1"])[0, 1]
        assert r_out > 0.95
        assert r_out > r_x1
        # Noise sd is 0.5: no honest model of revenue can score far below it.
        assert lb["rmse_mean"].min() > 0.4

    def test_basic_and_formula_linear_reg_agree_on_complete_data(self, revenue_data):
        res, _ = _run(revenue_data, cv=vfold_cv(revenue_data, v=3, seed=1))
        lb = res.leaderboard().set_index("wflow_id")["rmse_mean"]
        assert lb["basic_linear_reg"] == pytest.approx(lb["formula_1_linear_reg"], rel=1e-6)

    def test_recipes_carry_the_outcome_whatever_the_preset(self):
        info = {"n_categorical": 1, "n_numeric": 60, "is_high_dim": True}
        for preset in ("quick", "interpretable", "full", "boosting"):
            recipes = _build_recipes(info, preset, "revenue")
            assert recipes
            for name, rec in recipes.items():
                assert rec.formula == "revenue ~ .", (preset, name)


class TestDefaultCvIsReproducible:
    def test_seed_keyword_defaults_to_an_integer(self):
        param = inspect.signature(auto_ml).parameters["seed"]
        assert param.kind is inspect.Parameter.KEYWORD_ONLY
        assert isinstance(param.default, int)

    def test_identical_calls_give_identical_leaderboards(self, revenue_data):
        a, _ = _run(revenue_data)
        b, _ = _run(revenue_data)
        pd.testing.assert_frame_equal(a.leaderboard(), b.leaderboard())

    def test_seed_changes_the_folds(self, revenue_data):
        a, _ = _run(revenue_data, seed=1)
        b, _ = _run(revenue_data, seed=2)
        c, _ = _run(revenue_data, seed=1)
        col = "rmse_mean"
        la = a.leaderboard().set_index("wflow_id")[col]
        lb = b.leaderboard().set_index("wflow_id")[col]
        lc = c.leaderboard().set_index("wflow_id")[col]
        assert not np.allclose(la.sort_index(), lb.sort_index())
        pd.testing.assert_series_equal(la, lc)


class TestQuickPresetKeepsBothPreprocessors:
    def test_recipe_and_formula_twins_differ_when_data_has_missing_values(self, revenue_data):
        """The recipe imputes; the formula path does not. They are not duplicates."""
        df = revenue_data.copy()
        rng = np.random.default_rng(3)
        df.loc[rng.choice(len(df), 40, replace=False), "x2"] = np.nan
        wfs = auto_ml(
            revenue_data,
            outcome="revenue",
            preset="quick",
            verbose=False,
            n_jobs=1,
            suppress_warnings=True,
        ).workflow_set.workflows
        assert len(wfs) == 6
        basic = wfs["basic_linear_reg"].fit(df).predict(revenue_data)[".pred"].to_numpy()
        plain = wfs["formula_1_linear_reg"].fit(df).predict(revenue_data)[".pred"].to_numpy()
        assert not np.allclose(basic, plain)
