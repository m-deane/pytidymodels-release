"""Tests for Feature Selection Phase 1 filter improvements.

Covers:
- Change 1: StepVif method='ts' (HAC-corrected VIF)
- Change 2: StepSelectCorr corr_method='spearman_ts' and drop_policy='higher_index'
- Change 3: StepPvalue fdr_method='bh'/'by' (Benjamini-Hochberg / Benjamini-Yekutieli)
- Change 4: StepFilterAnova vectorised f_regression (20-100x speedup)
"""

import numpy as np
import pandas as pd
import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_ts_df(n=200, seed=42):
    """Return a time-series-like DataFrame with two highly correlated features
    (x1 and x2 are random walks so they share strong autocorrelation) and one
    independent predictor (x3)."""
    rng = np.random.default_rng(seed)
    x1 = np.cumsum(rng.standard_normal(n))
    x2 = x1 + rng.standard_normal(n) * 0.05  # nearly identical to x1 -> high VIF
    x3 = rng.standard_normal(n)
    y = x1 * 0.5 + x3 * 1.5 + rng.standard_normal(n) * 0.1
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})


def _make_multitest_df(n=300, n_null=18, n_signal=2, seed=7):
    """Return a DataFrame with a few signal features and many null features.

    Under a strict per-test alpha=0.05 all null features might occasionally
    pass.  FDR correction (BH) should be less conservative than a Bonferroni-
    style correction and retain at least the genuine signal features.
    """
    rng = np.random.default_rng(seed)
    data = {}
    y = rng.standard_normal(n)
    # Signal: high correlation to y
    for i in range(n_signal):
        data[f"signal_{i}"] = y + rng.standard_normal(n) * 0.05
    # Null: pure noise
    for i in range(n_null):
        data[f"null_{i}"] = rng.standard_normal(n)
    data["y"] = y
    return pd.DataFrame(data)


# ===========================================================================
# Change 1 — StepVif method='ts' (HAC-corrected VIF)
# ===========================================================================


class TestStepVifTsMethod:

    def test_ts_method_parameter_accepted(self):
        """StepVif accepts method='ts' without raising."""
        from py_recipes.steps.advanced_selection import StepVif

        step = StepVif(threshold=5.0, method="ts", outcome="y")
        assert step.method == "ts"

    def test_invalid_method_rejected(self):
        """Unknown method string raises ValueError at construction."""
        from py_recipes.steps.advanced_selection import StepVif

        with pytest.raises(ValueError, match="method must be"):
            StepVif(threshold=5.0, method="bogus")

    def test_ts_vif_produces_finite_values(self):
        """method='ts' prep must complete and produce finite VIF scores."""
        from py_recipes.steps.advanced_selection import StepVif

        df = _make_ts_df()
        step = StepVif(threshold=50.0, method="ts", outcome="y")
        prepared = step.prep(df, training=True)
        assert prepared._is_prepared
        assert len(prepared._vif_scores) > 0
        # All stored VIF values must be finite (or np.inf as sentinel)
        for feat, vif in prepared._vif_scores.items():
            assert np.isfinite(vif) or vif == float("inf"), f"Non-finite VIF for {feat}: {vif}"

    def test_ts_vif_drops_high_vif_feature(self):
        """With a tight threshold, method='ts' should drop the near-duplicate feature."""
        from py_recipes.steps.advanced_selection import StepVif

        df = _make_ts_df()
        # x1 and x2 are nearly identical -> one of them should be removed
        step = StepVif(threshold=5.0, method="ts", outcome="y")
        prepared = step.prep(df, training=True)
        selected = prepared._selected_features
        # At most one of x1/x2 should survive
        both_present = "x1" in selected and "x2" in selected
        assert not both_present, f"Both highly collinear features survived VIF filter: {selected}"

    def test_standard_and_ts_both_remove_collinear(self):
        """Both method='standard' and method='ts' should remove highly collinear x2."""
        from py_recipes.steps.advanced_selection import StepVif

        df = _make_ts_df()
        for method in ("standard", "ts"):
            step = StepVif(threshold=5.0, method=method, outcome="y")
            prepared = step.prep(df, training=True)
            selected = prepared._selected_features
            both_in = "x1" in selected and "x2" in selected
            assert not both_in, f"method='{method}': both collinear features retained: {selected}"

    def test_bake_removes_dropped_columns(self):
        """bake() must return a DataFrame without the dropped feature."""
        from py_recipes.steps.advanced_selection import StepVif

        df = _make_ts_df()
        step = StepVif(threshold=5.0, method="ts", outcome="y")
        prepared = step.prep(df, training=True)
        result = prepared.bake(df)
        dropped = prepared._removed_features
        for col in dropped:
            assert col not in result.columns, f"Dropped feature '{col}' still in baked data"


# ===========================================================================
# Change 2 — StepSelectCorr: corr_method='spearman_ts' and drop_policy
# ===========================================================================


class TestStepSelectCorrExtensions:

    def _make_corr_df(self, n=150, seed=3):
        rng = np.random.default_rng(seed)
        x1 = np.cumsum(rng.standard_normal(n))
        x2 = x1 + rng.standard_normal(n) * 0.1  # highly correlated with x1
        x3 = rng.standard_normal(n)  # independent
        y = x1 * 0.8 + rng.standard_normal(n) * 0.5
        return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "y": y})

    def test_spearman_ts_accepted(self):
        """corr_method='spearman_ts' must be accepted by StepSelectCorr."""
        from py_recipes.steps.feature_selection import StepSelectCorr

        step = StepSelectCorr(
            outcome="y", threshold=0.9, method="multicollinearity", corr_method="spearman_ts"
        )
        assert step.corr_method == "spearman_ts"

    def test_invalid_corr_method_rejected(self):
        """Unknown corr_method raises ValueError during prep."""
        from py_recipes.steps.feature_selection import StepSelectCorr

        df = self._make_corr_df()
        step = StepSelectCorr(
            outcome="y", threshold=0.9, method="multicollinearity", corr_method="unknown_method"
        )
        with pytest.raises(ValueError, match="corr_method must be"):
            step.prep(df, training=True)

    def test_spearman_ts_removes_correlated_feature(self):
        """spearman_ts should detect the near-duplicate and remove one of x1/x2."""
        from py_recipes.steps.feature_selection import StepSelectCorr

        df = self._make_corr_df()
        step = StepSelectCorr(
            outcome="y", threshold=0.9, method="multicollinearity", corr_method="spearman_ts"
        )
        prepared = step.prep(df, training=True)
        kept = prepared.columns_to_keep
        both_in = "x1" in kept and "x2" in kept
        assert not both_in, f"spearman_ts: both correlated features kept: {kept}"

    def test_drop_policy_higher_index(self):
        """drop_policy='higher_index' must drop the column at the higher index position."""
        from py_recipes.steps.feature_selection import StepSelectCorr

        df = self._make_corr_df()
        # x2 has higher column index than x1; both are highly correlated
        step = StepSelectCorr(
            outcome="y",
            threshold=0.9,
            method="multicollinearity",
            corr_method="pearson",
            drop_policy="higher_index",
        )
        prepared = step.prep(df, training=True)
        kept = prepared.columns_to_keep
        # x2 (higher index) should be dropped; x1 should remain
        assert "x2" not in kept, f"drop_policy='higher_index' should drop x2, got: {kept}"
        assert "x1" in kept, f"drop_policy='higher_index' should keep x1, got: {kept}"

    def test_drop_policy_lower_corr_with_y(self):
        """drop_policy='lower_corr' should keep the feature more correlated with y."""
        from py_recipes.steps.feature_selection import StepSelectCorr

        rng = np.random.default_rng(99)
        n = 200
        y = rng.standard_normal(n)
        # x1: well-correlated with y; x2: near-copy of x1 but low corr with y
        x1 = y + rng.standard_normal(n) * 0.05
        x2 = x1 + rng.standard_normal(n) * 0.05  # corr with x1 > 0.99
        df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})
        step = StepSelectCorr(
            outcome="y",
            threshold=0.9,
            method="multicollinearity",
            corr_method="pearson",
            drop_policy="lower_corr",
        )
        prepared = step.prep(df, training=True)
        kept = prepared.columns_to_keep
        # x1 has higher |corr| with y than x2 (because x2 = x1 + noise ~ x1)
        # so x1 should be kept and x2 dropped
        assert "x1" in kept, f"drop_policy='lower_corr' should keep x1: {kept}"
        assert "x2" not in kept, f"drop_policy='lower_corr' should drop x2: {kept}"

    def test_invalid_drop_policy_rejected(self):
        """Unknown drop_policy raises ValueError during prep."""
        from py_recipes.steps.feature_selection import StepSelectCorr

        df = self._make_corr_df()
        step = StepSelectCorr(
            outcome="y", threshold=0.9, method="multicollinearity", drop_policy="bogus_policy"
        )
        with pytest.raises(ValueError, match="drop_policy must be"):
            step.prep(df, training=True)

    def test_bake_preserves_kept_columns(self):
        """bake() must preserve columns_to_keep plus outcome plus non-numeric cols."""
        from py_recipes.steps.feature_selection import StepSelectCorr

        df = self._make_corr_df()
        step = StepSelectCorr(
            outcome="y",
            threshold=0.9,
            method="multicollinearity",
            corr_method="spearman_ts",
            drop_policy="higher_index",
        )
        prepared = step.prep(df, training=True)
        baked = prepared.bake(df)
        # Outcome must still be present
        assert "y" in baked.columns
        # All kept features must be present
        for col in prepared.columns_to_keep:
            assert col in baked.columns, f"Expected kept column '{col}' missing from baked data"


# ===========================================================================
# Change 3 — StepPvalue fdr_method='bh' / 'by'
# ===========================================================================


class TestStepPvalueFDR:

    def test_fdr_method_by_default(self):
        """Default fdr_method must be 'by' (Benjamini-Yekutieli)."""
        from py_recipes.steps.advanced_selection import StepPvalue

        step = StepPvalue(outcome="y")
        assert step.fdr_method == "by"

    def test_fdr_method_bh_accepted(self):
        """fdr_method='bh' must be accepted."""
        from py_recipes.steps.advanced_selection import StepPvalue

        step = StepPvalue(outcome="y", fdr_method="bh")
        assert step.fdr_method == "bh"

    def test_invalid_fdr_method_rejected(self):
        """Unknown fdr_method raises ValueError at construction."""
        from py_recipes.steps.advanced_selection import StepPvalue

        with pytest.raises(ValueError, match="fdr_method must be"):
            StepPvalue(outcome="y", fdr_method="bonferroni")

    def test_bh_retains_signal_features(self):
        """With BH correction on a multiple-testing dataset, genuine signals survive."""
        from py_recipes.steps.advanced_selection import StepPvalue

        df = _make_multitest_df()
        step = StepPvalue(outcome="y", threshold=0.05, fdr_method="bh")
        prepared = step.prep(df, training=True)
        selected = prepared._selected_features
        # Both signal features should be selected under BH
        for i in range(2):
            assert (
                f"signal_{i}" in selected
            ), f"Signal feature signal_{i} not selected under BH FDR correction"

    def test_bh_stores_adjusted_pvalues(self):
        """Prepared step must expose _adjusted_pvalues dict."""
        from py_recipes.steps.advanced_selection import StepPvalue

        df = _make_multitest_df()
        step = StepPvalue(outcome="y", threshold=0.05, fdr_method="bh")
        prepared = step.prep(df, training=True)
        assert hasattr(prepared, "_adjusted_pvalues")
        assert len(prepared._adjusted_pvalues) > 0

    def test_bh_less_conservative_than_raw(self):
        """BH should retain at least as many features as a tight raw alpha cut."""
        from py_recipes.steps.advanced_selection import StepPvalue

        df = _make_multitest_df()
        # Very tight raw threshold (Bonferroni-like)
        bonf_alpha = 0.05 / 20  # 20 features
        step_raw = StepPvalue(outcome="y", threshold=bonf_alpha, fdr_method=None)
        step_bh = StepPvalue(outcome="y", threshold=0.05, fdr_method="bh")
        prep_raw = step_raw.prep(df, training=True)
        prep_bh = step_bh.prep(df, training=True)
        # BH at 0.05 should keep >= features than Bonferroni-corrected alpha
        assert len(prep_bh._selected_features) >= len(prep_raw._selected_features)

    def test_by_method_accepted_and_runs(self):
        """fdr_method='by' must complete without error."""
        from py_recipes.steps.advanced_selection import StepPvalue

        df = _make_multitest_df()
        step = StepPvalue(outcome="y", threshold=0.05, fdr_method="by")
        prepared = step.prep(df, training=True)
        assert prepared._is_prepared
        assert len(prepared._adjusted_pvalues) > 0

    def test_no_fdr_unchanged_behaviour(self):
        """fdr_method=None must use raw p-values (same as before)."""
        from py_recipes.steps.advanced_selection import StepPvalue

        df = _make_multitest_df()
        step = StepPvalue(outcome="y", threshold=0.05, fdr_method=None)
        prepared = step.prep(df, training=True)
        # _adjusted_pvalues should match raw _pvalues when fdr_method is None
        for feat in prepared._pvalues:
            assert prepared._adjusted_pvalues[feat] == pytest.approx(
                prepared._pvalues[feat], rel=1e-9
            ), f"Mismatch for {feat}: raw={prepared._pvalues[feat]}, adj={prepared._adjusted_pvalues[feat]}"

    def test_bake_returns_selected_columns(self):
        """bake() must return only the selected columns + outcome."""
        from py_recipes.steps.advanced_selection import StepPvalue

        df = _make_multitest_df()
        step = StepPvalue(outcome="y", threshold=0.05, fdr_method="bh")
        prepared = step.prep(df, training=True)
        baked = prepared.bake(df)
        assert "y" in baked.columns
        for col in baked.columns:
            if col != "y":
                assert col in prepared._selected_features


# ===========================================================================
# Change 4 — StepFilterAnova vectorised f_regression
# ===========================================================================


class TestStepFilterAnovaVectorised:

    def _make_numeric_df(self, n=200, n_feat=10, seed=5):
        rng = np.random.default_rng(seed)
        y = rng.standard_normal(n)
        cols = {
            f"x{i}": rng.standard_normal(n) + y * (0.5 if i < 3 else 0.0) for i in range(n_feat)
        }
        cols["y"] = y
        return pd.DataFrame(cols)

    def test_vectorised_path_completes(self):
        """StepFilterAnova prep must complete without error on numeric data."""
        from py_recipes.steps.filter_supervised import StepFilterAnova

        df = self._make_numeric_df()
        step = StepFilterAnova(outcome="y", top_n=5)
        prepared = step.prep(df, training=True)
        assert prepared._is_prepared
        assert len(prepared._selected_features) == 5

    def test_vectorised_matches_scipy_reference(self):
        """Scores from the vectorised path must match scipy.stats.pearsonr reference
        for the simple numeric-vs-numeric case."""
        from py_recipes.steps.filter_supervised import StepFilterAnova
        from scipy import stats as sp_stats

        rng = np.random.default_rng(42)
        n = 100
        y = rng.standard_normal(n)
        x1 = y + rng.standard_normal(n) * 0.3
        x2 = rng.standard_normal(n)
        df = pd.DataFrame({"x1": x1, "x2": x2, "y": y})

        # Run the step with use_pvalue=False to get F-statistics directly
        step = StepFilterAnova(outcome="y", top_n=2, use_pvalue=False)
        prepared = step.prep(df, training=True)
        scores = prepared._scores

        # Reference: scipy f_regression
        from sklearn.feature_selection import f_regression

        X_arr = df[["x1", "x2"]].values
        f_ref, _ = f_regression(X_arr, y)
        ref = dict(zip(["x1", "x2"], f_ref.tolist()))

        for feat in ("x1", "x2"):
            assert scores[feat] == pytest.approx(
                ref[feat], rel=1e-6
            ), f"F-stat mismatch for {feat}: got {scores[feat]}, expected {ref[feat]}"

    def test_categorical_outcome_still_works(self):
        """Categorical outcome path (per-column f_oneway) must still function."""
        from py_recipes.steps.filter_supervised import StepFilterAnova

        rng = np.random.default_rng(11)
        n = 150
        groups = np.where(rng.standard_normal(n) > 0, "A", "B")
        x1 = np.where(groups == "A", 1.0, 0.0) + rng.standard_normal(n) * 0.2
        x2 = rng.standard_normal(n)
        df = pd.DataFrame({"x1": x1, "x2": x2, "y": groups})
        step = StepFilterAnova(outcome="y", top_n=2)
        prepared = step.prep(df, training=True)
        assert prepared._is_prepared
        # x1 should score higher than x2 as it separates the groups
        assert prepared._scores["x1"] > prepared._scores["x2"]

    def test_top_n_selection(self):
        """top_n=3 must select exactly 3 features."""
        from py_recipes.steps.filter_supervised import StepFilterAnova

        df = self._make_numeric_df(n_feat=8)
        step = StepFilterAnova(outcome="y", top_n=3)
        prepared = step.prep(df, training=True)
        assert len(prepared._selected_features) == 3

    def test_top_p_selection(self):
        """top_p=0.3 must select 30% of features."""
        from py_recipes.steps.filter_supervised import StepFilterAnova

        df = self._make_numeric_df(n_feat=10)
        step = StepFilterAnova(outcome="y", top_p=0.3)
        prepared = step.prep(df, training=True)
        expected = max(1, int(10 * 0.3))
        assert len(prepared._selected_features) == expected

    def test_bake_drops_unselected(self):
        """bake() must drop features not in _selected_features."""
        from py_recipes.steps.filter_supervised import StepFilterAnova

        df = self._make_numeric_df(n_feat=6)
        step = StepFilterAnova(outcome="y", top_n=2)
        prepared = step.prep(df, training=True)
        baked = prepared.bake(df)
        pred_cols = [c for c in baked.columns if c != "y"]
        assert set(pred_cols) == set(
            prepared._selected_features
        ), f"baked columns {pred_cols} != selected {prepared._selected_features}"
