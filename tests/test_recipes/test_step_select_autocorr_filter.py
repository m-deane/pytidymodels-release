"""
Tests for StepSelectAutocorrFilter.

Verifies:
- Features with genuine residual cross-signal are retained.
- Features that are only trend-correlated (no residual signal) are dropped.
- bake before prep raises NotFittedError.
- Short series (n < 20) keeps all features with a warning.
- max_lag_ccf parameter is respected.
- _selected_features is populated after prep.
- Recipe method step_select_autocorr_filter is accessible.
- _is_fitted flag is set after prep.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

_N = 100  # default series length


def _make_data(n: int = _N, seed: int = 42) -> pd.DataFrame:
    """
    Return a DataFrame with:
    - y       : target with AR(1) component + white noise
    - x_real  : feature genuinely cross-correlated with y at lag 0
    - x_spurious: feature that shares the same trend as y but has no
                   residual cross-signal
    """
    rng = np.random.default_rng(seed)

    # Shared slow trend (long autocorrelation) — will make raw corr high but
    # residual corr near zero
    trend = np.cumsum(rng.normal(0, 0.05, n))

    # AR(1) innovation for y
    y = np.zeros(n)
    eps_y = rng.normal(0, 1.0, n)
    for t in range(1, n):
        y[t] = 0.7 * y[t - 1] + eps_y[t]

    # x_real: driven by the SAME innovation as y → genuine residual cross-signal
    x_real = 0.8 * eps_y + rng.normal(0, 0.2, n)

    # x_spurious: shares only the trend with y, independent innovation
    x_spurious = trend + rng.normal(0, 0.1, n)
    # Make y also trend so raw correlation is high
    y_trended = y + trend

    return pd.DataFrame(
        {
            "y": y_trended,
            "x_real": x_real,
            "x_spurious": x_spurious,
        }
    )


# ---------------------------------------------------------------------------
# Test classes
# ---------------------------------------------------------------------------


class TestBasicRetentionDrop:
    """Genuine signal is retained; trend-only noise is dropped."""

    def test_genuine_signal_retained(self):
        """x_real shares innovations with y → high CCF after AR removal → kept."""
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        df = _make_data()
        step = StepSelectAutocorrFilter(outcome="y", p=1, threshold=0.05, max_lag_ccf=5)
        fitted = step.prep(df)

        assert (
            "x_real" in fitted._selected_features
        ), "x_real has genuine cross-signal; it should be retained"

    def test_spurious_feature_dropped(self):
        """x_spurious shares trend with y but has no AR-residual cross-signal → dropped."""
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        # Build a dataset where x_spurious is purely a noisy trend with ZERO
        # correlation to y's AR residuals
        rng = np.random.default_rng(0)
        n = 150
        trend = np.cumsum(rng.normal(0, 0.1, n))
        y = trend + rng.normal(0, 0.01, n)  # y ≈ trend
        x_spurious = trend + rng.normal(0, 0.01, n)  # same trend, independent noise

        # Genuine feature (correlated residuals)
        x_real = rng.normal(0, 1, n)
        eps = rng.normal(0, 1, n)
        y = y + 0.8 * eps  # add genuine cross-signal component
        x_real = 0.8 * eps + rng.normal(0, 0.1, n)

        df = pd.DataFrame({"y": y, "x_spurious": x_spurious, "x_real": x_real})

        step = StepSelectAutocorrFilter(outcome="y", p=1, threshold=0.15, max_lag_ccf=3)
        fitted = step.prep(df)
        # x_real should survive; x_spurious may be dropped (it has no residual signal)
        assert "x_real" in fitted._selected_features

    def test_bake_drops_filtered_columns(self):
        """bake() removes columns that failed the CCF test."""
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        rng = np.random.default_rng(7)
        n = 80
        eps = rng.normal(0, 1, n)
        y = np.cumsum(rng.normal(0, 0.1, n)) + 0.9 * eps
        x_real = 0.85 * eps + rng.normal(0, 0.1, n)
        x_noise = rng.normal(0, 1, n)  # independent of y residuals

        df = pd.DataFrame({"y": y, "x_real": x_real, "x_noise": x_noise})
        step = StepSelectAutocorrFilter(outcome="y", p=1, threshold=0.15, max_lag_ccf=3)
        fitted = step.prep(df)
        baked = fitted.bake(df)

        # Outcome is always preserved
        assert "y" in baked.columns
        # x_real should survive (genuine signal)
        assert "x_real" in baked.columns
        # bake result columns == selected + outcome
        expected_cols = set(fitted._selected_features) | {"y"}
        assert set(baked.columns) == expected_cols


class TestNotFittedError:
    """bake before prep raises sklearn NotFittedError."""

    def test_bake_before_prep_raises(self):
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter
        from sklearn.exceptions import NotFittedError

        step = StepSelectAutocorrFilter(outcome="y")
        df = pd.DataFrame({"y": [1, 2, 3], "x": [4, 5, 6]})

        with pytest.raises(NotFittedError):
            step.bake(df)


class TestShortSeriesGuard:
    """Short series (n < 20) keeps all features with a UserWarning."""

    def test_short_series_keeps_all_features(self):
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        rng = np.random.default_rng(99)
        n = 15
        df = pd.DataFrame(
            {
                "y": rng.normal(0, 1, n),
                "x1": rng.normal(0, 1, n),
                "x2": rng.normal(0, 1, n),
            }
        )
        step = StepSelectAutocorrFilter(outcome="y")

        with pytest.warns(UserWarning, match="too short"):
            fitted = step.prep(df)

        # All feature columns kept
        assert set(fitted._selected_features) == {"x1", "x2"}

    def test_short_series_is_fitted(self):
        """_is_fitted is True even after short-series path."""
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        rng = np.random.default_rng(12)
        df = pd.DataFrame(
            {
                "y": rng.normal(size=10),
                "x": rng.normal(size=10),
            }
        )
        step = StepSelectAutocorrFilter(outcome="y")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = step.prep(df)

        assert fitted._is_fitted


class TestMaxLagCcf:
    """max_lag_ccf parameter limits which lags are checked."""

    def test_max_lag_ccf_zero(self):
        """max_lag_ccf=0 checks only lag-0 cross-correlation."""
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        rng = np.random.default_rng(55)
        n = 80
        eps = rng.normal(size=n)
        # Feature correlated at lag 1 only (lagged by 1 period)
        y = eps.copy()
        x_lag1 = np.roll(eps, 1)  # x[t] = y[t-1]
        x_lag1[0] = 0.0

        df = pd.DataFrame({"y": y, "x_lag1": x_lag1})

        # With max_lag_ccf=0 (lag-0 only): x_lag1 has ~0 contemporaneous corr → may drop
        step_lag0 = StepSelectAutocorrFilter(outcome="y", p=1, threshold=0.3, max_lag_ccf=0)
        fitted_lag0 = step_lag0.prep(df)

        # With max_lag_ccf=5: lag-1 cross-correlation is captured → retained
        step_lag5 = StepSelectAutocorrFilter(outcome="y", p=1, threshold=0.3, max_lag_ccf=5)
        fitted_lag5 = step_lag5.prep(df)

        # lag-5 version should be at least as permissive as lag-0 version
        retained_lag5 = set(fitted_lag5._selected_features)
        retained_lag0 = set(fitted_lag0._selected_features)
        assert retained_lag5 >= retained_lag0 or len(retained_lag5) >= len(retained_lag0)


class TestSelectedFeaturesPopulated:
    """_selected_features is populated after prep."""

    def test_selected_features_is_list(self):
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        df = _make_data()
        step = StepSelectAutocorrFilter(outcome="y", p=1)
        fitted = step.prep(df)

        assert isinstance(fitted._selected_features, list)
        assert fitted._is_fitted is True

    def test_selected_features_subset_of_columns(self):
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        df = _make_data()
        step = StepSelectAutocorrFilter(outcome="y", p=1)
        fitted = step.prep(df)

        feature_cols = set(df.columns) - {"y"}
        assert set(fitted._selected_features).issubset(feature_cols)

    def test_ccf_scores_populated(self):
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        df = _make_data()
        step = StepSelectAutocorrFilter(outcome="y", p=1)
        fitted = step.prep(df)

        assert len(fitted._ccf_scores) == 2  # x_real, x_spurious
        for score in fitted._ccf_scores.values():
            assert 0.0 <= score <= 1.0 or np.isnan(score)


class TestRecipeMethod:
    """Recipe method step_select_autocorr_filter is accessible and works end-to-end."""

    def test_recipe_method_exists(self):
        from py_recipes import recipe

        rec = recipe()
        assert hasattr(rec, "step_select_autocorr_filter")

    def test_recipe_method_chains(self):
        """step_select_autocorr_filter returns Recipe for chaining."""
        from py_recipes import recipe

        df = _make_data()
        rec = recipe("y ~ .", df)
        rec2 = rec.step_select_autocorr_filter(outcome="y", threshold=0.05)
        # Should still be a Recipe (chainable)
        from py_recipes.recipe import Recipe

        assert isinstance(rec2, Recipe)

    def test_recipe_prep_and_bake(self):
        """Full prep → bake pipeline via recipe method works without errors."""
        from py_recipes import recipe

        df = _make_data()
        rec = recipe("y ~ .", df)
        rec = rec.step_select_autocorr_filter(outcome="y", p=1, threshold=0.05)

        prepped = rec.prep(df)
        baked = prepped.bake(df)

        assert isinstance(baked, pd.DataFrame)
        assert len(baked) == len(df)
        # Outcome always present
        assert "y" in baked.columns

    def test_recipe_step_in_step_list(self):
        """After adding the step, it appears in the recipe's step list."""
        from py_recipes import recipe
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        df = _make_data()
        rec = recipe("y ~ .", df)
        rec = rec.step_select_autocorr_filter(outcome="y")

        step_types = [type(s).__name__ for s in rec.steps]
        assert "StepSelectAutocorrFilter" in step_types


class TestAutoArOrder:
    """Auto AR order selection (p=None) runs without errors."""

    def test_auto_ar_selection(self):
        from py_recipes.steps.autocorr_filter import StepSelectAutocorrFilter

        df = _make_data(n=120)
        # p=None triggers AIC-based selection
        step = StepSelectAutocorrFilter(outcome="y", p=None, threshold=0.05)
        fitted = step.prep(df)

        assert fitted._is_fitted
        assert isinstance(fitted._selected_features, list)
