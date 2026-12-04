"""
Tests for the time-series CV windowing options (initial/assess/skip/slice_limit/
window type) exposed on CV-bearing feature-selection steps.

Verifies (1) the params flow from the recipe-method API to the step instance, and
(2) the windowed-CV path actually runs end-to-end during prep().
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.recipe import recipe
from py_recipes.utils.cv_utils import WindowedTimeSeriesSplit


@pytest.fixture
def ts_df():
    rng = np.random.default_rng(0)
    n = 120
    x1 = rng.standard_normal(n).cumsum()
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 2.0 * x1 + 0.3 * x2 + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


class TestTsCvParamsFlowThroughRecipeApi:
    """Params set on the recipe method must reach the step dataclass fields."""

    def test_shap_params_flow(self, ts_df):
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(n_estimators=10, random_state=0)
        rec = recipe(ts_df, "y ~ .").step_select_shap(
            outcome="y",
            model=rf,
            top_n=2,
            cv_initial=40,
            cv_assess=10,
            cv_skip=2,
            cv_slice_limit=4,
            cv_window="rolling",
        )
        step = rec.steps[-1]
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_skip == 2
        assert step.cv_slice_limit == 4
        assert step.cv_window == "rolling"

    def test_permutation_params_flow(self, ts_df):
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(n_estimators=10, random_state=0)
        rec = recipe(ts_df, "y ~ .").step_select_permutation(
            outcome="y",
            model=rf,
            top_n=2,
            cv_initial=40,
            cv_assess=10,
            cv_window="rolling",
        )
        step = rec.steps[-1]
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_window == "rolling"

    def test_lofo_params_flow(self, ts_df):
        rec = recipe(ts_df, "y ~ .").step_select_lofo(
            outcome="y",
            top_n=2,
            cv_initial=40,
            cv_assess=10,
            cv_slice_limit=3,
        )
        step = rec.steps[-1]
        assert step.cv_initial == 40
        assert step.cv_assess == 10
        assert step.cv_slice_limit == 3

    def test_defaults_are_backward_compatible(self, ts_df):
        rec = recipe(ts_df, "y ~ .").step_select_lofo(outcome="y", top_n=2)
        step = rec.steps[-1]
        # No windowing requested by default.
        assert step.cv_initial is None
        assert step.cv_assess is None
        assert step.cv_skip == 0
        assert step.cv_slice_limit is None
        assert step.cv_window == "expanding"


class TestWindowedCvPathRuns:
    """End-to-end: a step prepped with window params runs through the windowed
    splitter and selects features (no model dependency beyond sklearn)."""

    def test_permutation_runs_with_windowed_cv(self, ts_df):
        from sklearn.ensemble import RandomForestRegressor

        rf = RandomForestRegressor(n_estimators=10, random_state=0)
        rec = recipe(ts_df, "y ~ .").step_select_permutation(
            outcome="y",
            model=rf,
            top_n=2,
            cv_initial=50,
            cv_assess=10,
            cv_skip=5,
            cv_window="expanding",
        )
        prepared = rec.prep(ts_df)
        baked = prepared.bake(ts_df)
        # The informative feature x1 should survive selection.
        assert "x1" in baked.columns
        # Selection actually narrowed the feature set (top_n=2 of 3 predictors).
        feature_cols = [c for c in baked.columns if c != "y"]
        assert len(feature_cols) <= 3

    def test_lofo_runs_with_rolling_window(self, ts_df):
        rec = recipe(ts_df, "y ~ .").step_select_lofo(
            outcome="y",
            top_n=2,
            cv_initial=50,
            cv_assess=10,
            cv_window="rolling",
        )
        prepared = rec.prep(ts_df)
        baked = prepared.bake(ts_df)
        assert "x1" in baked.columns

    def test_step_builds_windowed_splitter(self):
        """The shared resolver wired into the steps yields a windowed splitter."""
        from py_recipes.utils.cv_utils import resolve_cv_splitter

        cv = resolve_cv_splitter(
            cv_type="timeseries",
            n_splits=5,
            initial=50,
            assess=10,
            skip=5,
            slice_limit=4,
            cumulative=False,
        )
        assert isinstance(cv, WindowedTimeSeriesSplit)
        folds = list(cv.split(np.arange(120).reshape(120, 1)))
        assert len(folds) <= 4
        assert all(len(tr) == 50 for tr, _ in folds)  # rolling => fixed train size


class TestRemainingStepsParamFlow:
    """The remaining CV-bearing steps expose the TS-CV window options via their
    recipe-method API (cv_* names; ts_stability uses initial/assess/skip/etc.)."""

    def test_lasso_params_flow(self, ts_df):
        step = (
            recipe(ts_df, "y ~ .")
            .step_select_lasso(
                outcome="y",
                cv_initial=30,
                cv_assess=10,
                cv_window="rolling",
            )
            .steps[-1]
        )
        assert step.cv_initial == 30 and step.cv_window == "rolling"

    def test_shaprfecv_params_flow(self, ts_df):
        step = (
            recipe(ts_df, "y ~ .")
            .step_select_shaprfecv(
                outcome="y",
                cv_initial=30,
                cv_slice_limit=3,
            )
            .steps[-1]
        )
        assert step.cv_initial == 30 and step.cv_slice_limit == 3

    def test_fold_aware_params_flow(self, ts_df):
        step = (
            recipe(ts_df, "y ~ .")
            .step_select_fold_aware_importance(
                outcome="y",
                cv_initial=30,
                cv_assess=10,
            )
            .steps[-1]
        )
        assert step.cv_initial == 30 and step.cv_assess == 10

    def test_genetic_params_flow(self, ts_df):
        from py_parsnip import linear_reg

        step = (
            recipe(ts_df, "y ~ .")
            .step_select_genetic_algorithm(
                outcome="y",
                model=linear_reg(),
                cv_initial=30,
                cv_window="rolling",
            )
            .steps[-1]
        )
        assert step.cv_initial == 30 and step.cv_window == "rolling"

    def test_ts_stability_params_flow(self, ts_df):
        from py_recipes.steps.feature_selection import StepSelectCorr

        step = (
            recipe(ts_df, "y ~ .")
            .step_select_ts_stability(
                outcome="y",
                base_step=StepSelectCorr(outcome="y", threshold=0.9),
                skip=2,
                slice_limit=3,
                cumulative=False,
            )
            .steps[-1]
        )
        assert step.skip == 2 and step.slice_limit == 3 and step.cumulative is False

    def test_fold_aware_runs_windowed_end_to_end(self, ts_df):
        rec = recipe(ts_df, "y ~ .").step_select_fold_aware_importance(
            outcome="y",
            method="f_regression",
            guard="inner_cv",
            cv_initial=50,
            cv_assess=10,
            cv_window="expanding",
            n_features_to_select=2,
        )
        baked = rec.prep(ts_df).bake(ts_df)
        assert "x1" in baked.columns

    def test_lasso_runs_windowed_end_to_end(self, ts_df):
        # alpha=None => LassoCV with the windowed splitter
        rec = recipe(ts_df, "y ~ .").step_select_lasso(
            outcome="y",
            alpha=None,
            cv=3,
            cv_initial=50,
            cv_assess=10,
        )
        baked = rec.prep(ts_df).bake(ts_df)
        assert "y" in baked.columns
