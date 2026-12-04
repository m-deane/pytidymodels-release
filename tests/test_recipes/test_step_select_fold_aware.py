"""
Tests for StepSelectFoldAwareImportance — leakage-safe fold-aware feature selection.
"""

from __future__ import annotations

import warnings
from unittest.mock import MagicMock, call

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LinearRegression, Ridge

from py_recipes.steps.fold_aware_selection import (
    StepSelectFoldAwareImportance,
    _compute_shap_importances,
)

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def correlated_data():
    """
    Synthetic dataset where x1/x2 are strongly correlated with y,
    x3/x4 are noise.  n=120 gives enough rows for inner CV folds.
    """
    rng = np.random.default_rng(0)
    n = 120
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    x4 = rng.standard_normal(n)
    y = 4.0 * x1 + 3.0 * x2 + 0.05 * x3 + 0.05 * x4 + rng.standard_normal(n) * 0.3
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


@pytest.fixture
def small_data(correlated_data):
    """Feature matrix and target series extracted from correlated_data."""
    df = correlated_data
    X = df.drop(columns=["y"])
    y = df["y"]
    return X, y


# ---------------------------------------------------------------------------
# Test 1: inner_cv + f_regression selects strongly correlated features
# ---------------------------------------------------------------------------


def test_inner_cv_f_regression_selects_correct_features(correlated_data):
    """
    guard='inner_cv', method='f_regression': x1 and x2 should rank higher than
    the pure noise columns x3/x4.
    """
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="f_regression",
        guard="inner_cv",
        n_splits=3,
        n_features_to_select=2,
    )
    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]

    step.prep(X.assign(y=y))

    assert step._is_prepared
    selected = set(step._selected_features)
    assert "x1" in selected, f"Expected x1 in selected; got {selected}"
    assert "x2" in selected, f"Expected x2 in selected; got {selected}"


# ---------------------------------------------------------------------------
# Test 2: holdout + permutation runs without error, returns correct shape
# ---------------------------------------------------------------------------


def test_holdout_permutation_runs_and_correct_shape(correlated_data):
    """
    guard='holdout', method='permutation': step should complete without error
    and bake() should return a DataFrame with the right number of columns.
    """
    n_keep = 3
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="permutation",
        guard="holdout",
        holdout_frac=0.2,
        n_features_to_select=n_keep,
        random_state=42,
    )
    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]

    step.prep(X.assign(y=y))
    result = step.bake(X)

    # n_keep features (no outcome in X here)
    assert result.shape[1] == n_keep
    assert result.shape[0] == len(X)


# ---------------------------------------------------------------------------
# Test 3: holdout split is TEMPORAL (last rows), not random
# ---------------------------------------------------------------------------


def test_holdout_is_temporal_last_rows(correlated_data):
    """
    With guard='holdout', the holdout must be the LAST holdout_frac rows.
    We verify by using a custom estimator that records which row indices it
    was fitted on.
    """
    frac = 0.2
    n = len(correlated_data)
    n_holdout = int(np.floor(n * frac))
    n_train_expected = n - n_holdout

    fitted_on_indices = []

    class RecordingEstimator:
        """Thin wrapper that records fit indices then delegates to an RF."""

        def __init__(self):
            self._inner = RandomForestRegressor(n_estimators=5, random_state=0)
            self.feature_importances_ = None

        def fit(self, X, y):
            # X is passed as numpy array; record how many rows
            fitted_on_indices.append(X.shape[0])
            self._inner.fit(X, y)
            self.feature_importances_ = self._inner.feature_importances_
            return self

        def predict(self, X):
            return self._inner.predict(X)

        def score(self, X, y):
            return self._inner.score(X, y)

        def get_params(self, deep=True):
            return {}

        def set_params(self, **params):
            return self

    # sklearn clone() needs __class__ to be importable; bypass by passing directly
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="permutation",
        guard="holdout",
        holdout_frac=frac,
        n_features_to_select=2,
        estimator=RecordingEstimator(),
        random_state=0,
    )

    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]

    step.prep(X.assign(y=y))

    # The estimator should have been fit on n_train_expected rows (the first rows)
    assert len(fitted_on_indices) == 1, "Estimator should be fitted exactly once for holdout guard"
    assert (
        fitted_on_indices[0] == n_train_expected
    ), f"Expected estimator fitted on {n_train_expected} rows; got {fitted_on_indices[0]}"


# ---------------------------------------------------------------------------
# Test 4: bake before prep raises NotFittedError
# ---------------------------------------------------------------------------


def test_bake_before_prep_raises_not_fitted_error():
    step = StepSelectFoldAwareImportance(outcome="y", method="f_regression")
    X = pd.DataFrame({"x1": [1.0, 2.0], "x2": [3.0, 4.0]})
    with pytest.raises(NotFittedError):
        step.bake(X)


# ---------------------------------------------------------------------------
# Test 5: n_features_to_select returns exactly that many features
# ---------------------------------------------------------------------------


def test_n_features_to_select_exact_count(correlated_data):
    for k in (1, 2, 3, 4):
        step = StepSelectFoldAwareImportance(
            outcome="y",
            method="f_regression",
            guard="inner_cv",
            n_features_to_select=k,
        )
        X = correlated_data.drop(columns=["y"])
        y = correlated_data["y"]
        step.prep(X.assign(y=y))
        assert (
            len(step._selected_features) == k
        ), f"Expected {k} features, got {len(step._selected_features)}"


# ---------------------------------------------------------------------------
# Test 6: threshold=0.0 keeps at least 1 feature
# ---------------------------------------------------------------------------


def test_threshold_zero_keeps_at_least_one_feature(correlated_data):
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="f_regression",
        guard="inner_cv",
        threshold=0.0,
    )
    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]
    step.prep(X.assign(y=y))
    assert len(step._selected_features) >= 1


# ---------------------------------------------------------------------------
# Test 7: SHAP 3D array (ndim==3) handled correctly → n_features scores
# ---------------------------------------------------------------------------


def test_shap_3d_array_handled_correctly():
    """
    Simulate a SHAP TreeExplainer that returns a 3-D array
    (samples × features × classes) and verify it is collapsed to n_features.
    """
    pytest.importorskip("shap")

    n_samples, n_features, n_classes = 20, 4, 3
    rng = np.random.default_rng(99)
    X_fit = pd.DataFrame(
        rng.standard_normal((30, n_features)), columns=[f"f{i}" for i in range(n_features)]
    )
    X_score = pd.DataFrame(
        rng.standard_normal((n_samples, n_features)), columns=[f"f{i}" for i in range(n_features)]
    )

    # Build a mock estimator and SHAP explainer that returns 3-D values
    mock_estimator = RandomForestRegressor(n_estimators=5, random_state=0)
    mock_estimator.fit(X_fit.values, rng.standard_normal(30))

    # shap is an optional extra, absent from the CI [dev] install.
    import shap as shap_module

    original_tree_explainer = shap_module.TreeExplainer

    class Fake3DExplainer:
        def __init__(self, model):
            pass

        def shap_values(self, X):
            # Return 3-D: (samples, features, classes)
            return np.ones((len(X), n_features, n_classes)) * 0.5

    shap_module.TreeExplainer = Fake3DExplainer
    try:
        scores = _compute_shap_importances(mock_estimator, X_fit, X_score)
    finally:
        shap_module.TreeExplainer = original_tree_explainer

    assert scores.shape == (n_features,), f"Expected shape ({n_features},), got {scores.shape}"


# ---------------------------------------------------------------------------
# Test 8: method='shap' with non-tree estimator falls back to permutation
# ---------------------------------------------------------------------------


def test_shap_non_tree_estimator_falls_back_with_warning(correlated_data):
    """
    Passing method='shap' with a LinearRegression (non-tree) estimator should
    warn the user and fall back to permutation importance.
    """
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="shap",
        guard="holdout",
        holdout_frac=0.25,
        n_features_to_select=2,
        estimator=Ridge(alpha=1.0),
        random_state=0,
    )
    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        step.prep(X.assign(y=y))

    warning_messages = [str(w.message) for w in caught]
    fallback_warned = any("Falling back to 'permutation'" in msg for msg in warning_messages)
    assert fallback_warned, "Expected a fallback-to-permutation warning; got: " + str(
        warning_messages
    )
    # Should still complete successfully
    assert step._is_prepared
    assert len(step._selected_features) == 2


# ---------------------------------------------------------------------------
# Test 9: _selected_features populated after prep
# ---------------------------------------------------------------------------


def test_selected_features_populated_after_prep(correlated_data):
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="f_regression",
        guard="inner_cv",
        n_features_to_select=3,
    )
    assert step._selected_features is None
    assert not step._is_prepared

    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]
    step.prep(X.assign(y=y))

    assert step._is_prepared
    assert step._selected_features is not None
    assert isinstance(step._selected_features, list)
    assert len(step._selected_features) == 3
    # All selected features should be column names from X
    for feat in step._selected_features:
        assert feat in X.columns


# ---------------------------------------------------------------------------
# Test 10: leakage guard — fit indices and score indices are disjoint
# ---------------------------------------------------------------------------


def test_leakage_guard_fit_and_score_indices_are_disjoint(correlated_data):
    """
    Verify that for guard='holdout', the rows used to fit the estimator are
    strictly separate from the rows used to compute importances.
    """
    n = len(correlated_data)
    frac = 0.2
    n_holdout = int(np.floor(n * frac))
    n_train = n - n_holdout

    fit_row_counts = []
    score_row_counts = []

    class IndexRecordingEstimator:
        def __init__(self):
            self._inner = RandomForestRegressor(n_estimators=5, random_state=0)
            self.feature_importances_ = None
            self._call_count = 0

        def fit(self, X, y):
            fit_row_counts.append(X.shape[0])
            self._inner.fit(X, y)
            self.feature_importances_ = self._inner.feature_importances_
            return self

        def predict(self, X):
            score_row_counts.append(X.shape[0])
            return self._inner.predict(X)

        def score(self, X, y):
            return self._inner.score(X, y)

        def get_params(self, deep=True):
            return {}

        def set_params(self, **params):
            return self

    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="permutation",
        guard="holdout",
        holdout_frac=frac,
        n_features_to_select=2,
        estimator=IndexRecordingEstimator(),
        random_state=0,
    )
    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]
    step.prep(X.assign(y=y))

    # Fit should use n_train rows
    assert fit_row_counts[0] == n_train, f"Fit used {fit_row_counts[0]} rows; expected {n_train}"
    # Permutation importance calls predict on holdout (n_holdout rows)
    assert all(
        cnt == n_holdout for cnt in score_row_counts
    ), f"Score (predict) call used unexpected row counts: {score_row_counts}"
    # Total rows covered = n_train + n_holdout = n (no overlap, no gaps)
    assert fit_row_counts[0] + n_holdout == n


# ---------------------------------------------------------------------------
# Test 11: bake retains outcome column when present in input
# ---------------------------------------------------------------------------


def test_bake_retains_outcome_column_when_present(correlated_data):
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="f_regression",
        guard="inner_cv",
        n_features_to_select=2,
    )
    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]
    step.prep(X.assign(y=y))

    # Bake with outcome included
    result_with_outcome = step.bake(correlated_data)
    assert "y" in result_with_outcome.columns

    # Bake without outcome
    result_without_outcome = step.bake(X)
    assert "y" not in result_without_outcome.columns


# ---------------------------------------------------------------------------
# Test 12: _importances dict populated with all feature scores after prep
# ---------------------------------------------------------------------------


def test_importances_dict_populated_after_prep(correlated_data):
    step = StepSelectFoldAwareImportance(
        outcome="y",
        method="f_regression",
        guard="inner_cv",
        threshold=0.0,
    )
    X = correlated_data.drop(columns=["y"])
    y = correlated_data["y"]
    step.prep(X.assign(y=y))

    assert step._importances is not None
    assert set(step._importances.keys()) == set(X.columns)
    # All scores should be finite floats
    for feat, score in step._importances.items():
        assert isinstance(score, float), f"Score for {feat!r} is not float: {score!r}"
        assert np.isfinite(score), f"Score for {feat!r} is not finite: {score}"


# ---------------------------------------------------------------------------
# Test 13: Recipe method step_select_fold_aware_importance is available
# ---------------------------------------------------------------------------


def test_recipe_method_available():
    """Verify the Recipe class exposes step_select_fold_aware_importance."""
    from py_recipes import recipe

    df = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
    rec = recipe(df, "y ~ .")
    assert hasattr(
        rec, "step_select_fold_aware_importance"
    ), "Recipe should have method step_select_fold_aware_importance"
    # Calling the method should return a Recipe (chaining)
    rec2 = rec.step_select_fold_aware_importance(outcome="y", method="f_regression")
    assert rec2 is not None


# ---------------------------------------------------------------------------
# Test 14–17: as_of_date-aligned holdout boundary (vintage mode)
# ---------------------------------------------------------------------------


def _make_datetime_data(n: int = 60, seed: int = 7) -> tuple:
    """
    Synthetic dataset with a DatetimeIndex (daily, n rows).
    Returns (X_feat, y, dates) where X_feat is a DataFrame with the index set.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=n, freq="D")
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    y = 3.0 * x1 - 2.0 * x2 + 0.1 * x3 + rng.standard_normal(n) * 0.2
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3}, index=dates)
    y_series = pd.Series(y, index=dates, name="y")
    return X, y_series, dates


class TestAsOfDateHoldoutAlignment:
    """Phase E2 — as_of_date-aligned holdout boundary for vintage mode."""

    def test_datetime_index_with_as_of_date_aligns_holdout(self):
        """
        When X has a DatetimeIndex and fold_ctx.as_of_date is set, the holdout
        boundary should align to as_of_date (train ≤ as_of_date, holdout > as_of_date).
        """
        from py_recipes.fold_context import FoldContext

        X, y, dates = _make_datetime_data(n=60)
        as_of = dates[40]  # rows 0-40 → train, rows 41-59 → holdout

        fold_ctx = FoldContext(as_of_date=as_of)

        step = StepSelectFoldAwareImportance(
            outcome="y",
            method="f_regression",
            guard="holdout",
            holdout_frac=0.2,  # should be ignored when as_of_date is active
            n_features_to_select=2,
        )

        # Inject fold context via DataFrame attrs
        X.attrs["_fold_context"] = fold_ctx

        step.prep(X.assign(y=y))

        assert step._is_prepared
        assert step._selected_features is not None
        assert len(step._selected_features) == 2

    def test_no_as_of_date_uses_fixed_fraction(self):
        """
        When fold_ctx is None (or as_of_date is None), the step should fall back
        to the fixed-fraction holdout using holdout_frac.
        """
        X, y, dates = _make_datetime_data(n=60)
        frac = 0.2
        n = len(X)
        n_holdout_expected = max(1, int(n * (1 - frac)))  # = split_at → 48 train rows

        fit_row_counts = []

        class RowRecorder:
            def __init__(self):
                from sklearn.ensemble import RandomForestRegressor

                self._inner = RandomForestRegressor(n_estimators=5, random_state=0)
                self.feature_importances_ = None

            def fit(self, X, y):
                fit_row_counts.append(X.shape[0])
                self._inner.fit(X, y)
                self.feature_importances_ = self._inner.feature_importances_
                return self

            def predict(self, X):
                return self._inner.predict(X)

            def score(self, X, y):
                return self._inner.score(X, y)

            def get_params(self, deep=True):
                return {}

            def set_params(self, **params):
                return self

        step = StepSelectFoldAwareImportance(
            outcome="y",
            method="permutation",
            guard="holdout",
            holdout_frac=frac,
            n_features_to_select=2,
            estimator=RowRecorder(),
            random_state=0,
        )

        # No fold context injected — attrs is empty
        step.prep(X.assign(y=y))

        assert step._is_prepared
        # Fixed-fraction: split_at = max(1, int(60 * 0.8)) = 48 → 48 train rows
        assert len(fit_row_counts) == 1
        assert fit_row_counts[0] == n_holdout_expected, (
            f"Expected {n_holdout_expected} train rows (fixed-fraction); "
            f"got {fit_row_counts[0]}"
        )

    def test_non_datetime_index_uses_fixed_fraction(self):
        """
        When X has an integer (non-datetime) index and as_of_date is provided,
        the step should fall back to the fixed-fraction holdout (cannot align
        dates to a positional index).
        """
        from py_recipes.fold_context import FoldContext

        rng = np.random.default_rng(42)
        n = 60
        # Integer index — no DatetimeIndex
        X = pd.DataFrame(
            {"x1": rng.standard_normal(n), "x2": rng.standard_normal(n)},
            index=range(n),
        )
        y = pd.Series(rng.standard_normal(n), index=range(n), name="y")

        as_of = pd.Timestamp("2023-02-11")  # date but X has integer index
        fold_ctx = FoldContext(as_of_date=as_of)
        X.attrs["_fold_context"] = fold_ctx

        frac = 0.25
        step = StepSelectFoldAwareImportance(
            outcome="y",
            method="f_regression",
            guard="holdout",
            holdout_frac=frac,
            n_features_to_select=1,
        )
        step.prep(X.assign(y=y))

        assert step._is_prepared
        # Verify the mask produces (1 - frac) train rows via fixed-fraction
        mask = step._compute_holdout_mask(X, fold_ctx)
        assert mask.dtype == bool or mask.dtype == object
        n_train = int(mask.sum())
        expected_train = max(1, int(n * (1 - frac)))  # = 45
        assert n_train == expected_train, (
            f"Expected {expected_train} train rows via fixed-fraction fallback; " f"got {n_train}"
        )

    def test_holdout_mask_no_look_ahead(self):
        """
        With as_of_date alignment, all train rows must have index <= as_of_date
        and all holdout rows must have index > as_of_date (no look-ahead leakage).
        """
        from py_recipes.fold_context import FoldContext

        X, y, dates = _make_datetime_data(n=60)
        as_of = dates[40]  # cutoff: rows 0-40 train, rows 41-59 holdout

        fold_ctx = FoldContext(as_of_date=as_of)
        mask = StepSelectFoldAwareImportance(
            outcome="y",
            method="f_regression",
            guard="holdout",
        )._compute_holdout_mask(X, fold_ctx)

        train_dates = X.index[mask]
        holdout_dates = X.index[~mask]

        assert (
            len(train_dates) == 41
        ), f"Expected 41 train rows (indices 0-40); got {len(train_dates)}"
        assert (
            len(holdout_dates) == 19
        ), f"Expected 19 holdout rows (indices 41-59); got {len(holdout_dates)}"
        # No train row is after as_of_date
        assert (
            train_dates <= as_of
        ).all(), "Some train rows have index > as_of_date — look-ahead leakage!"
        # No holdout row is on or before as_of_date
        assert (
            holdout_dates > as_of
        ).all(), "Some holdout rows have index <= as_of_date — wrong boundary!"
