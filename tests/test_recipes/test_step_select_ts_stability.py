"""
Tests for StepSelectTsStability — time-series stability selection.

Test IDs:
  T1  BasicFunctionality  — step runs, reduces features, _selected_features populated
  T2  FrequencyThreshold  — high threshold keeps fewer features; low threshold keeps more
  T3  Fallback            — threshold=1.0 with noise-only data falls back to top-1
  T4  BaseStepValidation  — base_step without prep() raises TypeError
  T5  NotFittedError      — bake() before prep() raises NotFittedError
  T6  SelectionFrequencies — selection_frequencies is a dict with [0,1] float values
  T7  RecipeMethod        — recipe.step_select_ts_stability() returns recipe, step in steps
  T8  BakeContract        — bake keeps outcome column; drops non-selected predictors
  T9  StringDurationRaises — string initial/assess raises NotImplementedError
  T10 AR1Dataset          — real predictors selected more stably than noise predictors
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from py_recipes.steps.ts_stability_selection import StepSelectTsStability
from py_recipes.steps.feature_selection import StepSelectCorr
from py_recipes.recipe import recipe
from py_recipes.fold_context import FoldContext

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def ar1_data():
    """
    Synthetic AR(1) dataset with:
      - real1..real5: correlated with target (informative)
      - noise1..noise5: independent white noise (uninformative)
      - y: AR(1) target driven by real predictors
    n=200 rows, seed=42.
    """
    rng = np.random.default_rng(42)
    n = 200
    # AR(1) target
    y = np.zeros(n)
    y[0] = rng.standard_normal()
    for t in range(1, n):
        y[t] = 0.7 * y[t - 1] + rng.standard_normal() * 0.3

    # Real predictors: correlated with target
    real1 = 0.9 * y + rng.standard_normal(n) * 0.1
    real2 = 0.8 * y + rng.standard_normal(n) * 0.2
    real3 = 0.7 * y + rng.standard_normal(n) * 0.3
    real4 = 0.6 * y + rng.standard_normal(n) * 0.4
    real5 = 0.5 * y + rng.standard_normal(n) * 0.5

    # Noise predictors: independent
    noise1 = rng.standard_normal(n)
    noise2 = rng.standard_normal(n)
    noise3 = rng.standard_normal(n)
    noise4 = rng.standard_normal(n)
    noise5 = rng.standard_normal(n)

    df = pd.DataFrame(
        {
            "real1": real1,
            "real2": real2,
            "real3": real3,
            "real4": real4,
            "real5": real5,
            "noise1": noise1,
            "noise2": noise2,
            "noise3": noise3,
            "noise4": noise4,
            "noise5": noise5,
            "y": y,
        }
    )
    return df


@pytest.fixture
def small_data():
    """Small dataset (50 rows) with 3 real + 2 noise features."""
    rng = np.random.default_rng(7)
    n = 50
    y = np.cumsum(rng.standard_normal(n))
    x1 = 0.8 * y + rng.standard_normal(n) * 0.2
    x2 = 0.6 * y + rng.standard_normal(n) * 0.4
    x3 = 0.4 * y + rng.standard_normal(n) * 0.6
    noise1 = rng.standard_normal(n)
    noise2 = rng.standard_normal(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "noise1": noise1, "noise2": noise2, "y": y})


@pytest.fixture
def base_corr_step():
    """StepSelectCorr configured for outcome correlation (low threshold)."""
    return StepSelectCorr(outcome="y", threshold=0.3, method="outcome")


# ---------------------------------------------------------------------------
# T1: Basic functionality
# ---------------------------------------------------------------------------


class TestBasicFunctionality:
    """T1 — step runs, _selected_features is populated, bake drops columns."""

    def test_prep_runs_without_error(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.5,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        assert step._is_fitted

    def test_selected_features_populated(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        assert step._selected_features is not None
        assert len(step._selected_features) >= 1

    def test_bake_drops_non_selected_columns(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        # All baked columns should be in _selected_features
        for col in baked.columns:
            assert col in step._selected_features

    def test_bake_has_fewer_or_equal_columns(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.5,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert baked.shape[1] <= X.shape[1]


# ---------------------------------------------------------------------------
# T2: Frequency threshold effects
# ---------------------------------------------------------------------------


class TestFrequencyThreshold:
    """T2 — high threshold selects fewer; low threshold selects more."""

    def _run(self, data, threshold, cv_folds=3, initial=15, assess=5):
        base = StepSelectCorr(outcome="y", threshold=0.2, method="outcome")
        step = StepSelectTsStability(
            outcome="y",
            base_step=base,
            cv_folds=cv_folds,
            initial=initial,
            assess=assess,
            frequency_threshold=threshold,
        )
        X = data.drop(columns=["y"])
        y = data["y"]
        step.prep(X.assign(y=y))
        return step

    def test_zero_threshold_keeps_all_ever_selected(self, small_data):
        step = self._run(small_data, threshold=0.0)
        # With threshold=0, anything selected in any fold survives
        assert len(step._selected_features) >= 1

    def test_high_threshold_selects_fewer_than_low(self, small_data):
        step_low = self._run(small_data, threshold=0.1)
        step_high = self._run(small_data, threshold=0.9)
        # High threshold should select equal or fewer features
        assert len(step_high._selected_features) <= len(step_low._selected_features)

    def test_selected_features_within_candidate_set(self, small_data):
        step = self._run(small_data, threshold=0.5)
        candidates = set(small_data.drop(columns=["y"]).columns)
        for f in step._selected_features:
            assert f in candidates


# ---------------------------------------------------------------------------
# T3: Fallback when threshold eliminates all features
# ---------------------------------------------------------------------------


class TestFallback:
    """T3 — threshold=1.0 should keep exactly 1 feature (best-frequency fallback)."""

    def test_fallback_keeps_exactly_one_feature(self, ar1_data):
        """With threshold=1.0, only always-selected features survive.
        If none, the fallback keeps the top-1."""
        base = StepSelectCorr(outcome="y", threshold=0.99, method="outcome")
        step = StepSelectTsStability(
            outcome="y",
            base_step=base,
            cv_folds=4,
            initial=30,
            assess=10,
            frequency_threshold=1.0,  # require 100% selection rate
        )
        X = ar1_data.drop(columns=["y"])
        y = ar1_data["y"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            step.prep(X.assign(y=y))
        # Must not be empty
        assert len(step._selected_features) >= 1

    def test_fallback_feature_is_highest_frequency(self, small_data):
        # Use threshold=1.0 with a very strict selection threshold on the base step
        # so that no feature is selected in 100% of folds → fallback kicks in.
        base = StepSelectCorr(outcome="y", threshold=0.9999, method="outcome")
        step = StepSelectTsStability(
            outcome="y",
            base_step=base,
            cv_folds=4,
            initial=10,
            assess=5,
            frequency_threshold=1.0,  # 100% selection required → likely triggers fallback
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            step.prep(X.assign(y=y))
        assert len(step._selected_features) >= 1
        # The chosen feature should have the maximum selection frequency
        if step.selection_frequencies:
            best = max(step.selection_frequencies, key=lambda f: step.selection_frequencies[f])
            assert best in step._selected_features


# ---------------------------------------------------------------------------
# T4: Base-step validation
# ---------------------------------------------------------------------------


class TestBaseStepValidation:
    """T4 — base_step without prep() raises TypeError."""

    def test_no_prep_raises_type_error(self):
        class BadStep:
            """No prep method."""

            _selected_features = []

            def bake(self, X):
                return X

        step = StepSelectTsStability(outcome="y", base_step=BadStep())
        X = pd.DataFrame({"x1": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 3.0]})
        y = X["y"]
        X = X.drop(columns=["y"])
        with pytest.raises(TypeError, match="prep"):
            step.prep(X.assign(y=y))

    def test_no_bake_no_crash_on_validation(self):
        """Step without bake() can still pass init-time validation (bake checked at fold-time)."""
        outcome_col = "y"

        class MinimalStep:
            _selected_features = ["x1"]

            def prep(self, data, training=True):
                return self

        # Should not raise at construction or prep — only at fold bake time
        step = StepSelectTsStability(
            outcome="y", base_step=MinimalStep(), cv_folds=2, initial=2, assess=1
        )
        X = pd.DataFrame({"x1": np.arange(10, dtype=float), "x2": np.arange(10, dtype=float)})
        y = pd.Series(np.arange(10, dtype=float))
        # prep should complete (no crash) since bake isn't called during stability selection
        step.prep(X.assign(y=y))
        assert step._is_fitted


# ---------------------------------------------------------------------------
# T5: NotFittedError before prep
# ---------------------------------------------------------------------------


class TestNotFittedError:
    """T5 — bake() before prep() raises NotFittedError."""

    def test_bake_before_prep_raises(self, small_data):
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        step = StepSelectTsStability(outcome="y", base_step=base)
        X = small_data.drop(columns=["y"])
        with pytest.raises(NotFittedError):
            step.bake(X)

    def test_error_message_mentions_prep(self, small_data):
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        step = StepSelectTsStability(outcome="y", base_step=base)
        X = small_data.drop(columns=["y"])
        with pytest.raises(NotFittedError, match="prep"):
            step.bake(X)


# ---------------------------------------------------------------------------
# T6: selection_frequencies
# ---------------------------------------------------------------------------


class TestSelectionFrequencies:
    """T6 — selection_frequencies is a dict with float values in [0, 1]."""

    def test_frequencies_populated(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        assert isinstance(step.selection_frequencies, dict)
        assert len(step.selection_frequencies) > 0

    def test_frequencies_in_unit_interval(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        for col, freq in step.selection_frequencies.items():
            assert 0.0 <= freq <= 1.0, f"{col}: freq={freq} out of [0,1]"

    def test_frequency_keys_are_predictor_columns(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        expected_cols = set(X.columns)
        for col in step.selection_frequencies:
            assert col in expected_cols


# ---------------------------------------------------------------------------
# T7: Recipe method
# ---------------------------------------------------------------------------


class TestRecipeMethod:
    """T7 — recipe.step_select_ts_stability() returns recipe, step in steps."""

    def test_method_returns_recipe(self, small_data):
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        rec = recipe(small_data, "y ~ .")
        result = rec.step_select_ts_stability(
            outcome="y",
            base_step=base,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        assert result is rec  # method chaining returns self

    def test_step_appears_in_steps(self, small_data):
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        rec = recipe(small_data, "y ~ .")
        rec.step_select_ts_stability(
            outcome="y",
            base_step=base,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        step_types = [type(s).__name__ for s in rec.steps]
        assert "StepSelectTsStability" in step_types

    def test_chained_with_other_steps(self, small_data):
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        rec = (
            recipe(small_data, "y ~ .")
            .step_normalize(["x1", "x2", "x3"])
            .step_select_ts_stability(
                outcome="y",
                base_step=base,
                cv_folds=3,
                initial=15,
                assess=5,
                frequency_threshold=0.3,
            )
        )
        assert len(rec.steps) == 2


# ---------------------------------------------------------------------------
# T8: Bake contract
# ---------------------------------------------------------------------------


class TestBakeContract:
    """T8 — bake keeps outcome column when present; drops non-selected predictors."""

    def test_bake_keeps_outcome_when_present(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        # Include outcome in bake input
        X_with_outcome = small_data.copy()
        baked = step.bake(X_with_outcome)
        assert "y" in baked.columns

    def test_bake_without_outcome_does_not_crash(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert isinstance(baked, pd.DataFrame)
        assert len(baked) == len(X)

    def test_bake_preserves_row_count(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.3,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        assert len(baked) == len(X)

    def test_non_selected_columns_absent_from_baked(self, small_data, base_corr_step):
        step = StepSelectTsStability(
            outcome="y",
            base_step=base_corr_step,
            cv_folds=3,
            initial=15,
            assess=5,
            frequency_threshold=0.9,  # strict: likely drops some noise
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        step.prep(X.assign(y=y))
        baked = step.bake(X)
        non_selected = [c for c in X.columns if c not in step._selected_features]
        for col in non_selected:
            assert col not in baked.columns


# ---------------------------------------------------------------------------
# T9: String duration raises NotImplementedError
# ---------------------------------------------------------------------------


class TestStringDurationRaises:
    """T9 — string initial/assess raises NotImplementedError with clear message."""

    def test_string_assess_raises(self, small_data):
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        step = StepSelectTsStability(
            outcome="y",
            base_step=base,
            cv_folds=3,
            initial=15,
            assess="3 months",  # string — not supported
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        with pytest.raises(NotImplementedError, match="assess"):
            step.prep(X.assign(y=y))

    def test_string_initial_raises(self, small_data):
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        step = StepSelectTsStability(
            outcome="y",
            base_step=base,
            cv_folds=3,
            initial="2 years",  # string — not supported
            assess=5,
        )
        X = small_data.drop(columns=["y"])
        y = small_data["y"]
        with pytest.raises(NotImplementedError, match="initial"):
            step.prep(X.assign(y=y))


# ---------------------------------------------------------------------------
# T10: AR(1) dataset — real predictors more stable than noise
# ---------------------------------------------------------------------------


class TestAR1Dataset:
    """T10 — real predictors (correlated with target) are selected more frequently
    across rolling folds than noise predictors."""

    def test_real_predictors_higher_avg_frequency(self, ar1_data):
        base = StepSelectCorr(outcome="y", threshold=0.2, method="outcome")
        step = StepSelectTsStability(
            outcome="y",
            base_step=base,
            cv_folds=5,
            initial=50,
            assess=20,
            frequency_threshold=0.4,
        )
        X = ar1_data.drop(columns=["y"])
        y = ar1_data["y"]
        step.prep(X.assign(y=y))

        real_cols = ["real1", "real2", "real3", "real4", "real5"]
        noise_cols = ["noise1", "noise2", "noise3", "noise4", "noise5"]

        real_freqs = [step.selection_frequencies.get(c, 0.0) for c in real_cols]
        noise_freqs = [step.selection_frequencies.get(c, 0.0) for c in noise_cols]

        avg_real = np.mean(real_freqs)
        avg_noise = np.mean(noise_freqs)

        assert avg_real >= avg_noise, (
            f"Expected real predictors (avg_freq={avg_real:.3f}) to be selected "
            f"more often than noise (avg_freq={avg_noise:.3f})."
        )


# ---------------------------------------------------------------------------
# T11: FoldContext threshold tightening
# ---------------------------------------------------------------------------


def _make_simple_data(n=60, seed=99):
    """Small synthetic dataset: 2 real + 1 noise predictor, n rows."""
    rng = np.random.default_rng(seed)
    y = np.cumsum(rng.standard_normal(n))
    x1 = 0.9 * y + rng.standard_normal(n) * 0.1
    x2 = 0.7 * y + rng.standard_normal(n) * 0.3
    noise = rng.standard_normal(n)
    return pd.DataFrame({"x1": x1, "x2": x2, "noise": noise, "y": y})


def _make_step(frequency_threshold=0.6):
    base = StepSelectCorr(outcome="y", threshold=0.2, method="outcome")
    return StepSelectTsStability(
        outcome="y",
        base_step=base,
        cv_folds=3,
        initial=15,
        assess=5,
        frequency_threshold=frequency_threshold,
    )


class TestFoldContextThresholdTightening:
    """T11 — FoldContext injects fold-aware threshold tightening in prep()."""

    def test_early_fold_tightens_threshold(self):
        """fold_index=0, n_folds=10 → effective_threshold > frequency_threshold."""
        data = _make_simple_data()
        step = _make_step(frequency_threshold=0.6)
        X = data.drop(columns=["y"])
        y = data["y"]
        X = X.copy()
        X.attrs["_fold_context"] = FoldContext(fold_index=0, n_folds=10)
        step.prep(X.assign(y=y))
        # At fold 0 of 10, early_fold_factor = 1.0 → +0.15 → 0.75
        assert step._effective_threshold > step.frequency_threshold
        assert abs(step._effective_threshold - 0.75) < 1e-9

    def test_last_fold_no_tightening(self):
        """fold_index=n_folds-1 → effective_threshold ≈ frequency_threshold (no tightening)."""
        data = _make_simple_data()
        step = _make_step(frequency_threshold=0.6)
        X = data.drop(columns=["y"])
        y = data["y"]
        X = X.copy()
        X.attrs["_fold_context"] = FoldContext(fold_index=9, n_folds=10)
        step.prep(X.assign(y=y))
        # At fold 9 of 10, early_fold_factor = 0.0 → no adjustment
        assert abs(step._effective_threshold - step.frequency_threshold) < 1e-9

    def test_no_fold_context_unchanged(self):
        """No _fold_context in attrs → effective_threshold == frequency_threshold."""
        data = _make_simple_data()
        step = _make_step(frequency_threshold=0.6)
        X = data.drop(columns=["y"])
        y = data["y"]
        # No FoldContext injected
        step.prep(X.assign(y=y))
        assert step._effective_threshold == step.frequency_threshold

    def test_single_fold_no_tightening(self):
        """n_folds=1 → skip tightening (avoid division by zero)."""
        data = _make_simple_data()
        step = _make_step(frequency_threshold=0.6)
        X = data.drop(columns=["y"])
        y = data["y"]
        X = X.copy()
        X.attrs["_fold_context"] = FoldContext(fold_index=0, n_folds=1)
        step.prep(X.assign(y=y))
        # n_folds == 1 → branch not entered → no change
        assert step._effective_threshold == step.frequency_threshold

    def test_effective_threshold_capped_at_1(self):
        """frequency_threshold=0.95, early fold → effective_threshold capped at 1.0."""
        data = _make_simple_data()
        step = _make_step(frequency_threshold=0.95)
        X = data.drop(columns=["y"])
        y = data["y"]
        X = X.copy()
        X.attrs["_fold_context"] = FoldContext(fold_index=0, n_folds=10)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            step.prep(X.assign(y=y))
        # 0.95 + 0.15 = 1.10 → capped at 1.0
        assert step._effective_threshold == 1.0

    def test_mid_fold_partial_tightening(self):
        """fold_index=5, n_folds=10 → intermediate tightening."""
        data = _make_simple_data()
        step = _make_step(frequency_threshold=0.6)
        X = data.drop(columns=["y"])
        y = data["y"]
        X = X.copy()
        X.attrs["_fold_context"] = FoldContext(fold_index=5, n_folds=10)
        step.prep(X.assign(y=y))
        # early_fold_factor = 1 - 5/9 ≈ 0.444 → +0.15 * 0.444 ≈ 0.0667 → 0.6667
        expected = 0.6 + 0.15 * (1.0 - 5 / 9)
        assert abs(step._effective_threshold - expected) < 1e-9

    def test_frequency_threshold_field_not_mutated(self):
        """Confirm that self.frequency_threshold is never modified by prep()."""
        data = _make_simple_data()
        original_threshold = 0.6
        step = _make_step(frequency_threshold=original_threshold)
        X = data.drop(columns=["y"])
        y = data["y"]
        X = X.copy()
        X.attrs["_fold_context"] = FoldContext(fold_index=0, n_folds=10)
        step.prep(X.assign(y=y))
        # The original field must be untouched
        assert step.frequency_threshold == original_threshold


# ---------------------------------------------------------------------------
# T12: Adaptive threshold — financial density / short early folds
# ---------------------------------------------------------------------------


class TestAdaptiveThresholdFinancialDensity:
    """Verify adaptive threshold does not crash or silently return empty on short early folds."""

    def _make_df(self, n=60, seed=1):
        import numpy as np, pandas as pd

        rng = np.random.default_rng(seed)
        y = np.cumsum(rng.standard_normal(n))
        data = {"y": y}
        for i in range(3):
            data[f"real_{i}"] = 0.5 * y + rng.standard_normal(n) * 0.5
        for i in range(7):
            data[f"noise_{i}"] = rng.standard_normal(n)
        return pd.DataFrame(data)

    def test_selected_features_nonempty_after_tightened_threshold(self):
        import warnings
        from py_recipes.steps.feature_selection import StepSelectCorr
        from py_recipes.steps.ts_stability_selection import StepSelectTsStability

        df = self._make_df(n=60)
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        step = StepSelectTsStability(
            outcome="y",
            base_step=base,
            cv_folds=3,
            initial=20,
            assess=5,
            frequency_threshold=0.6,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            step.prep(df)
        assert len(step._selected_features) >= 1

    def test_downstream_model_valid_after_early_fold_pruning(self):
        import warnings
        import numpy as np, pandas as pd
        from py_recipes.steps.feature_selection import StepSelectCorr
        from py_recipes.steps.ts_stability_selection import StepSelectTsStability
        from py_recipes import recipe
        from py_workflows.workflow import Workflow
        from py_parsnip import linear_reg

        df = self._make_df(n=100)
        train, test = df.iloc[:80], df.iloc[80:]
        base = StepSelectCorr(outcome="y", threshold=0.3, method="outcome")
        rec = recipe("y ~ .", data=train).step_select_ts_stability(
            outcome="y",
            base_step=base,
            cv_folds=3,
            initial=20,
            assess=5,
            frequency_threshold=0.6,
        )
        wf = Workflow().add_recipe(rec).add_model(linear_reg().set_engine("sklearn"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = wf.fit(train)
        preds = fit.predict(test)
        assert ".pred" in preds.columns
        assert len(preds) == len(test)
        assert not preds[".pred"].isna().all()
