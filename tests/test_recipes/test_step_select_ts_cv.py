"""
Tests for StepSelectTsCv — time-series CV-aligned feature selection.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.model_selection import KFold

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def simple_data():
    """
    200-row DataFrame with:
      * 'y'  — outcome
      * 'x1' — strongly correlated with y (signal)
      * 'x2' — moderately correlated with y (signal)
      * 'x3', 'x4' — noise (independent of y)
      * 'date' — daily dates (needed by TimeSeriesCV)
    """
    rng = np.random.default_rng(42)
    n = 200
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    x4 = rng.standard_normal(n)
    y = 3 * x1 + 2 * x2 + 0.05 * rng.standard_normal(n)
    dates = pd.date_range("2020-01-01", periods=n, freq="D")
    return pd.DataFrame({"date": dates, "y": y, "x1": x1, "x2": x2, "x3": x3, "x4": x4})


@pytest.fixture
def ts_cv(simple_data):
    """py_rsample TimeSeriesCV with 3 folds."""
    from py_rsample import time_series_cv

    return time_series_cv(
        data=simple_data,
        date_column="date",
        initial=100,
        assess=20,
        skip=10,
        cumulative=True,
    )


@pytest.fixture
def sklearn_kfold():
    """Standard sklearn KFold — used to check sklearn-splitter compatibility."""
    return KFold(n_splits=3, shuffle=False)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFRegression:
    """prep with importance_method='f_regression'."""

    def test_selects_features(self, simple_data, ts_cv):
        """Step should select at least x1 and x2 (high signal) when given n=2."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            n_features_to_select=2,
        )
        X = simple_data.drop(columns=["y", "date"])
        y = simple_data["y"]

        prepared = step.prep(simple_data.drop(columns=["date"]), training=True)

        assert prepared._is_fitted
        assert len(prepared._selected_features) == 2
        # Signals should dominate
        assert "x1" in prepared._selected_features
        assert "x2" in prepared._selected_features

    def test_selected_features_populated(self, simple_data, ts_cv):
        """_selected_features must be non-empty after prep."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            threshold=0.0,
        )
        prepared = step.prep(simple_data.drop(columns=["date"]))
        assert len(prepared._selected_features) >= 1

    def test_threshold_zero_keeps_at_least_one(self, simple_data, ts_cv):
        """With threshold=0.0 at least 1 feature must be kept."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            threshold=0.0,
        )
        prepared = step.prep(simple_data.drop(columns=["date"]))
        assert len(prepared._selected_features) >= 1

    def test_very_high_threshold_falls_back(self, simple_data, ts_cv):
        """Even an impossibly high threshold should keep at least 1 feature."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            threshold=1e12,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            prepared = step.prep(simple_data.drop(columns=["date"]))
        assert len(prepared._selected_features) >= 1


class TestPermutationImportance:
    """prep with importance_method='permutation'."""

    def test_runs_without_error(self, simple_data, ts_cv):
        """Permutation method should complete without raising."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="permutation",
            n_features_to_select=2,
            random_state=0,
        )
        prepared = step.prep(simple_data.drop(columns=["date"]))
        assert prepared._is_fitted
        assert len(prepared._selected_features) == 2

    def test_n_features_to_select_exact(self, simple_data, ts_cv):
        """n_features_to_select=3 should return exactly 3 features."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="permutation",
            n_features_to_select=3,
            random_state=0,
        )
        prepared = step.prep(simple_data.drop(columns=["date"]))
        assert len(prepared._selected_features) == 3


class TestBakeContract:
    """bake() contract tests."""

    def test_bake_before_prep_raises_not_fitted(self, simple_data):
        """bake must raise NotFittedError if called before prep."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(outcome="y", cv=None, importance_method="f_regression")
        X = simple_data.drop(columns=["y", "date"])
        with pytest.raises(NotFittedError):
            step.bake(X)

    def test_bake_drops_non_selected_columns(self, simple_data, ts_cv):
        """bake should remove columns not in _selected_features."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            n_features_to_select=2,
        )
        data_no_date = simple_data.drop(columns=["date"])
        prepared = step.prep(data_no_date)

        # bake on X only (no outcome column)
        X = data_no_date.drop(columns=["y"])
        baked = prepared.bake(X)

        # All returned columns must be in selected_features
        for col in baked.columns:
            assert col in prepared._selected_features or col == "y"

    def test_bake_keeps_outcome_when_present(self, simple_data, ts_cv):
        """bake should preserve the outcome column in the output."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            n_features_to_select=2,
        )
        data_no_date = simple_data.drop(columns=["date"])
        prepared = step.prep(data_no_date)
        baked = prepared.bake(data_no_date)
        assert "y" in baked.columns

    def test_bake_returns_only_selected_plus_outcome(self, simple_data, ts_cv):
        """bake output width equals n_features_to_select + 1 (outcome)."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        n = 2
        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            n_features_to_select=n,
        )
        data_no_date = simple_data.drop(columns=["date"])
        prepared = step.prep(data_no_date)
        baked = prepared.bake(data_no_date)
        # n selected features + outcome
        assert baked.shape[1] == n + 1


class TestCvFoldIsolation:
    """Verify that test-fold data does not contaminate importance training."""

    def test_no_future_data_in_training(self, simple_data, ts_cv):
        """
        For every fold the training rows must all precede the test rows when
        indexed chronologically.  This is an indirect check: we verify that
        RSplit.training() returns rows with earlier dates than RSplit.testing().
        """
        for split in ts_cv:
            train_df = split.training()
            test_df = split.testing()
            assert (
                train_df["date"].max() <= test_df["date"].min()
            ), "Temporal leakage: training set contains rows after test set start."


class TestTimeSeriesCvSplitter:
    """Works with py_rsample time_series_cv."""

    def test_with_time_series_cv_object(self, simple_data, ts_cv):
        """StepSelectTsCv should work end-to-end with TimeSeriesCV."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            n_features_to_select=2,
        )
        data_no_date = simple_data.drop(columns=["date"])
        prepared = step.prep(data_no_date)
        baked = prepared.bake(data_no_date)
        assert baked.shape[1] == 3  # 2 features + outcome


class TestSklearnSplitter:
    """Works with sklearn KFold (sklearn .split interface)."""

    def test_with_sklearn_kfold(self, simple_data, sklearn_kfold):
        """StepSelectTsCv should work with a standard sklearn KFold."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        data_no_date = simple_data.drop(columns=["date"])
        step = StepSelectTsCv(
            outcome="y",
            cv=sklearn_kfold,
            importance_method="f_regression",
            n_features_to_select=2,
        )
        prepared = step.prep(data_no_date)
        assert prepared._is_fitted
        assert len(prepared._selected_features) == 2


class TestEdgeCases:
    """Edge case handling."""

    def test_single_feature_input(self, simple_data, ts_cv):
        """Step should handle a single predictor without crashing."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        data_one_feat = simple_data[["y", "x1"]].copy()
        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            threshold=0.0,
        )
        prepared = step.prep(data_one_feat)
        assert prepared._is_fitted
        assert len(prepared._selected_features) >= 1

    def test_n_features_to_select_capped_at_n_cols(self, simple_data, ts_cv):
        """If n_features_to_select > available features, return all features."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        data_two_feats = simple_data[["y", "x1", "x2"]].copy()
        step = StepSelectTsCv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            n_features_to_select=100,  # more than available (2)
        )
        prepared = step.prep(data_two_feats)
        assert len(prepared._selected_features) == 2  # capped at available

    def test_invalid_importance_method_raises(self):
        """Constructing with an unknown method should raise ValueError."""
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        with pytest.raises(ValueError, match="importance_method"):
            StepSelectTsCv(outcome="y", cv=None, importance_method="bad_method")

    def test_recipe_method_integration(self, simple_data, ts_cv):
        """step_select_ts_cv recipe method should add the step to the pipeline."""
        from py_recipes import recipe

        data_no_date = simple_data.drop(columns=["date"])
        rec = recipe(data_no_date, "y ~ .").step_select_ts_cv(
            outcome="y",
            cv=ts_cv,
            importance_method="f_regression",
            n_features_to_select=2,
        )
        # The last step should be our class
        from py_recipes.steps.ts_cv_selection import StepSelectTsCv

        assert any(isinstance(s, StepSelectTsCv) for s in rec.steps)
