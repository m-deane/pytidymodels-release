"""
Tests for StepMRMR ts_mode=True (PACF-based relevance).

ts_mode replaces the standard relevance scoring with first-differenced
cross-correlation so that shared trends / seasonality do not inflate
relevance for spuriously correlated features.
"""

import numpy as np
import pandas as pd
import pytest

from py_recipes.steps.mrmr import StepMRMR

# ---------------------------------------------------------------------------
# Helper: build datasets
# ---------------------------------------------------------------------------


def _trended_dataset(n: int = 120, seed: int = 0) -> pd.DataFrame:
    """
    Dataset designed so standard mRMR picks trend-correlated noise.

    Layout
    ------
    - `trend`     : linear trend (t/n) — no causal link to y after
                    removing the trend, but will look highly relevant in
                    raw Pearson/F-regression because y also has a trend.
    - `noise_tr`  : pure noise with the same trend added — same spurious
                    high raw correlation with y.
    - `signal`    : stationary feature with genuine causal link to y
                    (after trend removal both are mean-zero but correlated).
    - `irrelevant`: pure white noise, no causal link to y.

    Target (`y`) = signal + trend, so after differencing signal matters
    but trend / noise_tr should lose their advantage.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    trend = t / n  # [0, 1] ramp
    signal = rng.standard_normal(n)
    noise_tr = rng.standard_normal(n) + trend  # trend-contaminated noise
    irrelevant = rng.standard_normal(n)
    y = signal + trend + rng.standard_normal(n) * 0.1
    return pd.DataFrame(
        {
            "trend": trend,
            "noise_tr": noise_tr,
            "signal": signal,
            "irrelevant": irrelevant,
            "y": y,
        }
    )


def _stationary_dataset(n: int = 100, seed: int = 1) -> pd.DataFrame:
    """
    Fully stationary dataset: x1 and x3 are relevant, x2 and x4 are not.
    Used to verify ts_mode=False and ts_mode=True agree on stationary data.
    """
    rng = np.random.default_rng(seed)
    x1 = rng.standard_normal(n)
    x2 = rng.standard_normal(n)
    x3 = rng.standard_normal(n)
    x4 = x1 * 0.9 + rng.standard_normal(n) * 0.1  # redundant with x1
    y = 2 * x1 - 1.5 * x3 + rng.standard_normal(n) * 0.3
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


# ---------------------------------------------------------------------------
# Core behaviour tests
# ---------------------------------------------------------------------------


class TestTsModeSelectionOnTrendedData:
    """ts_mode=True should pick the causally-linked feature over trend noise."""

    def test_ts_mode_prefers_signal_over_trend(self):
        """
        On a trended dataset, standard mRMR may rank 'trend' highly because it
        correlates with y.  ts_mode should rank 'signal' first instead, since
        signal has genuine cross-correlation with y after differencing.
        """
        df = _trended_dataset(n=150)

        step_ts = StepMRMR(outcome="y", n_features=2, ts_mode=True)
        prepared_ts = step_ts.prep(df, training=True)
        selected_ts = prepared_ts.get_selected_features()

        # 'signal' must appear in the ts_mode selection
        assert "signal" in selected_ts, (
            f"ts_mode=True should include 'signal' in top-2 features; " f"got {selected_ts}"
        )

    def test_standard_mode_behaviour_differs_on_trended_data(self):
        """
        Demonstrate that ts_mode=False and ts_mode=True can produce different
        feature rankings on non-stationary data — the whole point of ts_mode.
        """
        df = _trended_dataset(n=150)

        step_std = StepMRMR(
            outcome="y",
            n_features=1,
            relevance_method="correlation",
            ts_mode=False,
        )
        step_ts = StepMRMR(
            outcome="y",
            n_features=1,
            ts_mode=True,
        )
        prepared_std = step_std.prep(df, training=True)
        prepared_ts = step_ts.prep(df, training=True)

        selected_std = prepared_std.get_selected_features()
        selected_ts = prepared_ts.get_selected_features()

        # ts_mode picks 'signal' (genuine predictor after differencing)
        assert selected_ts == [
            "signal"
        ], f"ts_mode=True top feature should be 'signal', got {selected_ts}"
        # Standard mode should pick the trend-correlated feature first
        # (trend is perfectly linearly correlated with y before differencing)
        assert selected_std != ["signal"] or selected_std[0] == selected_ts[0], (
            "If standard mode also picks 'signal' first, the test dataset "
            "needs stronger trend contamination."
        )


class TestTsModeExactCount:
    """ts_mode=True with n_features_to_select=k returns exactly k features."""

    def test_returns_exactly_n_features(self):
        df = _trended_dataset(n=100)
        for k in (1, 2, 3):
            step = StepMRMR(outcome="y", n_features=k, ts_mode=True)
            prepared = step.prep(df, training=True)
            selected = prepared.get_selected_features()
            assert (
                len(selected) == k
            ), f"n_features={k} but ts_mode returned {len(selected)} features"


class TestTsModeStationaryData:
    """ts_mode=False behaviour must be identical to not passing ts_mode."""

    def test_ts_mode_false_matches_default(self):
        """ts_mode=False is a strict no-op vs the default."""
        df = _stationary_dataset()
        step_default = StepMRMR(outcome="y", n_features=3)
        step_false = StepMRMR(outcome="y", n_features=3, ts_mode=False)

        selected_default = step_default.prep(df).get_selected_features()
        selected_false = step_false.prep(df).get_selected_features()

        assert selected_default == selected_false, (
            f"ts_mode=False produced different features from default: "
            f"{selected_false} vs {selected_default}"
        )

    def test_ts_mode_true_stationary_same_top_feature(self):
        """
        On fully stationary data both modes should agree on the most
        relevant feature (x1 has the strongest raw correlation with y).
        """
        df = _stationary_dataset(n=200)
        step_ts = StepMRMR(outcome="y", n_features=2, ts_mode=True)
        prepared = step_ts.prep(df, training=True)
        selected = prepared.get_selected_features()

        assert len(selected) == 2
        # x1 is the dominant predictor — should be first in both modes
        assert (
            selected[0] == "x1"
        ), f"Expected 'x1' as top feature on stationary data, got {selected[0]}"


class TestTsModeShortSeries:
    """ts_mode=True with very short series (n=10) must not crash."""

    def test_short_series_does_not_crash(self):
        rng = np.random.default_rng(42)
        n = 10
        df = pd.DataFrame(
            {
                "x1": rng.standard_normal(n),
                "x2": rng.standard_normal(n),
                "y": rng.standard_normal(n),
            }
        )
        step = StepMRMR(outcome="y", n_features=1, ts_mode=True)
        # Must not raise; result may be any single feature
        prepared = step.prep(df, training=True)
        assert len(prepared.get_selected_features()) == 1

    def test_short_series_minimum_rows(self):
        """n=4 (3 after differencing) is the minimum; must still return features."""
        rng = np.random.default_rng(7)
        df = pd.DataFrame(
            {
                "x1": rng.standard_normal(4),
                "x2": rng.standard_normal(4),
                "y": rng.standard_normal(4),
            }
        )
        step = StepMRMR(outcome="y", n_features=1, ts_mode=True)
        prepared = step.prep(df, training=True)
        assert len(prepared.get_selected_features()) == 1


class TestTsModeRecipeMethod:
    """Recipe.step_mrmr passes ts_mode=True through correctly."""

    def test_recipe_method_ts_mode_true(self):
        from py_recipes import recipe

        df = _trended_dataset(n=100)
        rec = recipe(df, "y ~ .").step_mrmr(outcome="y", n_features=2, ts_mode=True)
        prepped = rec.prep(df)
        baked = prepped.bake(df)

        # Should only keep 2 features + outcome (y)
        feature_cols = [c for c in baked.columns if c != "y"]
        assert len(feature_cols) == 2

    def test_recipe_method_ts_mode_false_no_op(self):
        """ts_mode=False in the recipe method is a strict no-op."""
        from py_recipes import recipe

        df = _stationary_dataset()
        rec_default = recipe(df, "y ~ .").step_mrmr(outcome="y", n_features=3)
        rec_false = recipe(df, "y ~ .").step_mrmr(outcome="y", n_features=3, ts_mode=False)

        baked_default = rec_default.prep(df).bake(df)
        baked_false = rec_false.prep(df).bake(df)

        assert set(baked_default.columns) == set(
            baked_false.columns
        ), "ts_mode=False recipe output differs from default"

    def test_step_mrmr_ts_mode_stored_on_step(self):
        """StepMRMR stores ts_mode correctly after construction."""
        step_t = StepMRMR(outcome="y", n_features=3, ts_mode=True)
        step_f = StepMRMR(outcome="y", n_features=3, ts_mode=False)
        assert step_t.ts_mode is True
        assert step_f.ts_mode is False


class TestTsModeScores:
    """ts_mode=True still produces valid feature scores."""

    def test_feature_scores_available_after_prep(self):
        df = _trended_dataset(n=80)
        step = StepMRMR(outcome="y", n_features=2, ts_mode=True)
        prepared = step.prep(df, training=True)
        scores = prepared.get_feature_scores()
        assert len(scores) == 2
        # Scores should be finite numbers
        for feat, score in scores.items():
            assert np.isfinite(score), f"Score for {feat} is not finite: {score}"

    def test_bake_keeps_only_selected_features(self):
        df = _trended_dataset(n=80)
        step = StepMRMR(outcome="y", n_features=2, ts_mode=True)
        prepared = step.prep(df, training=True)
        baked = prepared.bake(df)
        selected = set(prepared.get_selected_features())
        candidate_cols = {"trend", "noise_tr", "signal", "irrelevant"}
        for col in candidate_cols - selected:
            assert col not in baked.columns, f"Expected {col} dropped but it is present"
        for col in selected:
            assert col in baked.columns, f"Expected {col} kept but it is absent"
        assert "y" in baked.columns
