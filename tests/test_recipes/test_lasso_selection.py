"""
Tests for step_select_lasso() – Lasso-based feature selection with LassoCV support.
"""

import pytest
import pandas as pd
import numpy as np
from py_recipes import recipe
from py_recipes.steps.lasso_selection import StepSelectLasso

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def synth_data():
    """Synthetic dataset: 10 numeric predictors, continuous outcome, n=200."""
    np.random.seed(0)
    n = 200
    # Only x0, x1, x2 are truly predictive; the rest are noise
    X = np.random.randn(n, 10)
    y = 5.0 * X[:, 0] - 3.0 * X[:, 1] + 2.0 * X[:, 2] + np.random.randn(n) * 0.5

    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(10)])
    df["target"] = y
    return df


@pytest.fixture
def train_test(synth_data):
    """Split synth_data into train (first 150) and test (last 50)."""
    return synth_data.iloc[:150].copy(), synth_data.iloc[150:].copy()


# ---------------------------------------------------------------------------
# 1. test_basic_fit_bake
# ---------------------------------------------------------------------------


class TestBasicFitBake:
    """Test that step_select_lasso fits and bakes correctly."""

    def test_basic_fit_bake_returns_dataframe(self, synth_data):
        """Recipe with step_select_lasso fits and bakes without error."""
        rec = recipe().step_select_lasso(outcome="target")
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        assert isinstance(result, pd.DataFrame)

    def test_basic_fit_bake_fewer_or_equal_columns(self, synth_data):
        """Result has fewer or equal columns than input (selection happened)."""
        rec = recipe().step_select_lasso(outcome="target")
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        assert len(result.columns) <= len(synth_data.columns)

    def test_basic_fit_bake_preserves_rows(self, synth_data):
        """Number of rows is preserved after bake."""
        rec = recipe().step_select_lasso(outcome="target")
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        assert len(result) == len(synth_data)

    def test_basic_fit_bake_keeps_outcome(self, synth_data):
        """Outcome column is always retained."""
        rec = recipe().step_select_lasso(outcome="target")
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        assert "target" in result.columns

    def test_basic_fit_bake_at_least_one_predictor(self, synth_data):
        """At least one predictor column is selected."""
        rec = recipe().step_select_lasso(outcome="target")
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        predictor_cols = [c for c in result.columns if c != "target"]
        assert len(predictor_cols) >= 1


# ---------------------------------------------------------------------------
# 2. test_explicit_alpha
# ---------------------------------------------------------------------------


class TestExplicitAlpha:
    """When alpha is provided, Lasso (not LassoCV) should be used."""

    def test_explicit_alpha_uses_lasso(self, synth_data):
        """Providing alpha=0.1 uses Lasso (not LassoCV)."""
        from sklearn.linear_model import Lasso, LassoCV

        step = StepSelectLasso(outcome="target", alpha=0.1)
        prepared = step.prep(synth_data)

        assert isinstance(prepared._fitted_model, Lasso)
        assert not isinstance(prepared._fitted_model, LassoCV)

    def test_auto_alpha_uses_lasso_cv(self, synth_data):
        """When alpha=None (default), LassoCV is used."""
        from sklearn.linear_model import LassoCV

        step = StepSelectLasso(outcome="target", alpha=None)
        prepared = step.prep(synth_data)

        assert isinstance(prepared._fitted_model, LassoCV)

    def test_explicit_alpha_produces_selection(self, synth_data):
        """Explicit alpha still results in a valid selection."""
        step = StepSelectLasso(outcome="target", alpha=0.5)
        prepared = step.prep(synth_data)
        result = prepared.bake(synth_data)

        assert isinstance(result, pd.DataFrame)
        assert len(result.columns) >= 1

    def test_explicit_alpha_recipe(self, synth_data):
        """Explicit alpha works via recipe().step_select_lasso(alpha=...)."""
        rec = recipe().step_select_lasso(outcome="target", alpha=0.2)
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        assert isinstance(result, pd.DataFrame)
        assert "target" in result.columns


# ---------------------------------------------------------------------------
# 3. test_threshold_median
# ---------------------------------------------------------------------------


class TestThresholdMedian:
    """threshold='median' should give a valid (possibly different) result to 'mean'."""

    def test_threshold_median_runs(self, synth_data):
        """threshold='median' completes without error."""
        step = StepSelectLasso(outcome="target", alpha=0.05, threshold="median")
        prepared = step.prep(synth_data)
        result = prepared.bake(synth_data)

        assert isinstance(result, pd.DataFrame)

    def test_threshold_mean_runs(self, synth_data):
        """threshold='mean' completes without error."""
        step = StepSelectLasso(outcome="target", alpha=0.05, threshold="mean")
        prepared = step.prep(synth_data)
        result = prepared.bake(synth_data)

        assert isinstance(result, pd.DataFrame)

    def test_threshold_float_runs(self, synth_data):
        """threshold=0.5 (float) completes without error."""
        step = StepSelectLasso(outcome="target", alpha=0.05, threshold=0.5)
        prepared = step.prep(synth_data)
        result = prepared.bake(synth_data)

        assert isinstance(result, pd.DataFrame)

    def test_threshold_median_vs_mean_column_counts(self, synth_data):
        """
        'median' and 'mean' thresholds give same-or-different column counts
        (both are valid as long as they run without error).
        """
        step_mean = StepSelectLasso(outcome="target", alpha=0.05, threshold="mean").prep(synth_data)
        step_median = StepSelectLasso(outcome="target", alpha=0.05, threshold="median").prep(
            synth_data
        )

        n_mean = len(step_mean.bake(synth_data).columns)
        n_median = len(step_median.bake(synth_data).columns)

        # Both must produce at least outcome + 1 predictor
        assert n_mean >= 2
        assert n_median >= 2

    def test_invalid_threshold_string_raises(self):
        """Passing an invalid threshold string should raise ValueError."""
        with pytest.raises(ValueError, match="threshold"):
            StepSelectLasso(outcome="target", threshold="mode")


# ---------------------------------------------------------------------------
# 4. test_features_selected
# ---------------------------------------------------------------------------


class TestFeaturesSelected:
    """selected_features_ attribute is set and is a list of column names."""

    def test_selected_features_attribute_exists(self, synth_data):
        """selected_features_ is accessible after prep."""
        step = StepSelectLasso(outcome="target")
        prepared = step.prep(synth_data)

        assert hasattr(prepared, "selected_features_")

    def test_selected_features_is_list(self, synth_data):
        """selected_features_ returns a list."""
        step = StepSelectLasso(outcome="target")
        prepared = step.prep(synth_data)

        assert isinstance(prepared.selected_features_, list)

    def test_selected_features_are_column_names(self, synth_data):
        """selected_features_ contains valid column names from the data."""
        step = StepSelectLasso(outcome="target")
        prepared = step.prep(synth_data)
        predictor_cols = [c for c in synth_data.columns if c != "target"]

        for feat in prepared.selected_features_:
            assert (
                feat in predictor_cols
            ), f"'{feat}' in selected_features_ is not a predictor column"

    def test_selected_features_not_empty(self, synth_data):
        """selected_features_ is not empty after prep."""
        step = StepSelectLasso(outcome="target")
        prepared = step.prep(synth_data)

        assert len(prepared.selected_features_) >= 1

    def test_selected_features_before_prep_raises(self):
        """Accessing selected_features_ before prep raises ValueError."""
        step = StepSelectLasso(outcome="target")
        with pytest.raises(ValueError, match="prepared"):
            _ = step.selected_features_

    def test_selected_features_dont_include_outcome(self, synth_data):
        """Outcome column must not appear in selected_features_."""
        step = StepSelectLasso(outcome="target")
        prepared = step.prep(synth_data)

        assert "target" not in prepared.selected_features_


# ---------------------------------------------------------------------------
# 5. test_single_predictor
# ---------------------------------------------------------------------------


class TestSinglePredictor:
    """Single predictor column should not raise an error."""

    def test_single_predictor_no_error(self):
        """Single predictor column runs without error."""
        np.random.seed(1)
        n = 50
        df = pd.DataFrame(
            {
                "x": np.random.randn(n),
                "target": np.random.randn(n),
            }
        )

        step = StepSelectLasso(outcome="target", alpha=0.01)
        prepared = step.prep(df)
        result = prepared.bake(df)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == n

    def test_single_predictor_keeps_at_least_one(self):
        """Even a single predictor is kept (edge-case guard)."""
        np.random.seed(2)
        n = 50
        df = pd.DataFrame(
            {
                "x": np.random.randn(n),
                "target": 3.0 * np.random.randn(n),
            }
        )

        step = StepSelectLasso(outcome="target", alpha=0.01)
        prepared = step.prep(df)

        assert len(prepared.selected_features_) >= 1

    def test_single_predictor_via_recipe(self):
        """Single predictor works via Recipe.step_select_lasso()."""
        np.random.seed(3)
        n = 80
        df = pd.DataFrame(
            {
                "x": np.random.randn(n),
                "target": 2.0 * np.random.randn(n),
            }
        )

        rec = recipe().step_select_lasso(outcome="target", alpha=0.01)
        prepped = rec.prep(df)
        result = prepped.bake(df)

        assert "target" in result.columns
        assert len(result) == n


# ---------------------------------------------------------------------------
# 6. test_pipeline_integration
# ---------------------------------------------------------------------------


class TestPipelineIntegration:
    """Works inside Recipe.prep().bake() with separate train/test data."""

    def test_train_test_split(self, train_test):
        """Step prepared on train data applies to test data without error."""
        train, test = train_test

        rec = recipe().step_select_lasso(outcome="target")
        prepped = rec.prep(train)

        result_train = prepped.bake(train)
        result_test = prepped.bake(test)

        assert isinstance(result_train, pd.DataFrame)
        assert isinstance(result_test, pd.DataFrame)
        # Same columns selected for both
        assert list(result_train.columns) == list(result_test.columns)

    def test_correct_row_count_after_split(self, train_test):
        """Baked train and test DataFrames have correct row counts."""
        train, test = train_test

        rec = recipe().step_select_lasso(outcome="target")
        prepped = rec.prep(train)

        assert len(prepped.bake(train)) == len(train)
        assert len(prepped.bake(test)) == len(test)

    def test_combined_with_normalize(self, synth_data):
        """step_select_lasso works after step_normalize."""
        num_cols = [c for c in synth_data.columns if c != "target"]
        rec = recipe().step_normalize(num_cols).step_select_lasso(outcome="target")
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == len(synth_data)

    def test_skip_preserves_all_columns(self, synth_data):
        """skip=True leaves data unchanged during bake."""
        rec = recipe().step_select_lasso(outcome="target", skip=True)
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        assert set(result.columns) == set(synth_data.columns)
        assert len(result) == len(synth_data)

    def test_top_n_parameter(self, synth_data):
        """top_n=3 keeps exactly 3 predictor features plus outcome."""
        rec = recipe().step_select_lasso(outcome="target", alpha=0.1, top_n=3)
        prepped = rec.prep(synth_data)
        result = prepped.bake(synth_data)

        predictor_cols = [c for c in result.columns if c != "target"]
        assert len(predictor_cols) == 3

    def test_preserves_non_numeric_columns(self, synth_data):
        """Non-numeric columns (e.g. a category column) are preserved by the step."""
        df = synth_data.copy()
        df["group"] = "A"

        # Test directly on the step (not via Recipe which manages its own columns)
        step = StepSelectLasso(outcome="target")
        prepared = step.prep(df)
        result = prepared.bake(df)

        assert "group" in result.columns


# ---------------------------------------------------------------------------
# All coefficients zero: no selection, never an arbitrary one
# ---------------------------------------------------------------------------


class TestAllCoefficientsZero:
    """A fit that zeroes every coefficient ranks no column above another.

    SelectFromModel's "mean" threshold over an all-zero |coef| vector is 0, so
    every column used to pass silently, looking like a real selection.
    """

    @staticmethod
    def _noise():
        rng = np.random.default_rng(7)
        n = 120
        df = pd.DataFrame(rng.normal(size=(n, 4)), columns=["a", "b", "c", "d"])
        df["target"] = rng.normal(size=n)
        return df

    @pytest.mark.parametrize(
        "kwargs",
        [{}, {"threshold": "median"}, {"top_n": 2}],
        ids=["mean", "median", "top_n"],
    )
    def test_all_zero_warns_and_keeps_every_candidate(self, kwargs):
        df = self._noise()
        step = StepSelectLasso(outcome="target", alpha=1e6, **kwargs)
        with pytest.warns(UserWarning, match="every Lasso coefficient is zero"):
            prepared = step.prep(df)
        assert np.all(prepared._fitted_model.coef_ == 0)
        assert prepared.selected_features_ == ["a", "b", "c", "d"]
        assert list(prepared.bake(df).columns) == ["a", "b", "c", "d", "target"]

    def test_a_non_zero_fit_does_not_warn(self, synth_data):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            prepared = StepSelectLasso(outcome="target", alpha=0.1).prep(synth_data)
        assert {"x0", "x1", "x2"} <= set(prepared.selected_features_)
        assert len(prepared.selected_features_) < 10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
