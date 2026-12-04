"""
Tests for three surgical fixes to StepSelectBlockPermutation and
StepSelectPurgedBackgroundSHAP (2026-05-12):

Fix 2b — feature_groups="auto": fold-local Spearman clustering
Fix 6a — fdr_method / alpha: BY-FDR on block-PIMP p-values
Fix 4  — feature_perturbation="auto" guard + use_partition_explainer
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from py_recipes.steps.block_permutation import StepSelectBlockPermutation
from py_recipes.steps.purged_background_shap import StepSelectPurgedBackgroundSHAP

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_data(n: int = 60, seed: int = 0) -> tuple:
    """
    4 features: x1/x2 are highly correlated pair (informative),
    x3/x4 are another correlated pair (noise).
    Returns (df, X, y).
    """
    rng = np.random.default_rng(seed)
    factor1 = rng.standard_normal(n).cumsum()
    factor2 = rng.standard_normal(n)
    x1 = factor1 + rng.standard_normal(n) * 0.05
    x2 = factor1 + rng.standard_normal(n) * 0.05
    x3 = factor2 + rng.standard_normal(n) * 0.05
    x4 = factor2 + rng.standard_normal(n) * 0.05
    y = 3.0 * factor1 + rng.standard_normal(n) * 0.1
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})
    X = df.drop(columns=["y"])
    return df, X, pd.Series(y, name="y")


# ---------------------------------------------------------------------------
# Fix 2b: feature_groups="auto"
# ---------------------------------------------------------------------------


class TestFeatureGroupsAuto:

    def test_feature_groups_auto_accepted(self):
        """StepSelectBlockPermutation(outcome='y', feature_groups='auto') constructs OK."""
        step = StepSelectBlockPermutation(outcome="y", feature_groups="auto")
        assert step.feature_groups == "auto"

    def test_feature_groups_auto_builds_clusters(self):
        """
        prep() with feature_groups='auto' on 4-feature data (2 correlated pairs)
        should produce _resolved_groups with at least one multi-feature cluster.
        """
        df, X, y = _make_data(n=60)
        step = StepSelectBlockPermutation(
            outcome="y",
            feature_groups="auto",
            block_size=5,
            n_repeats=3,
            random_state=0,
        )
        step.prep(df)
        assert step._resolved_groups is not None
        # At least one cluster should contain more than one feature
        multi_feature_clusters = [cols for cols in step._resolved_groups.values() if len(cols) > 1]
        assert (
            len(multi_feature_clusters) >= 1
        ), f"Expected at least 1 multi-feature cluster, got groups: {step._resolved_groups}"

    def test_feature_groups_auto_prep_and_bake(self):
        """prep() + bake() with feature_groups='auto' produces valid output."""
        df, X, y = _make_data(n=60)
        step = StepSelectBlockPermutation(
            outcome="y",
            feature_groups="auto",
            block_size=5,
            n_repeats=3,
            random_state=1,
        )
        step.prep(df)
        out = step.bake(X)
        assert isinstance(out, pd.DataFrame)
        assert len(out) == len(X)
        assert set(out.columns).issubset(set(X.columns))

    def test_feature_groups_invalid_raises(self):
        """feature_groups=42 raises ValueError."""
        with pytest.raises(ValueError, match="feature_groups must be a dict"):
            StepSelectBlockPermutation(outcome="y", feature_groups=42)

    def test_feature_groups_list_raises(self):
        """feature_groups=['x1', 'x2'] (a list, not a dict) raises ValueError."""
        with pytest.raises(ValueError, match="feature_groups must be a dict"):
            StepSelectBlockPermutation(outcome="y", feature_groups=["x1", "x2"])

    def test_feature_groups_none_backward_compat(self):
        """feature_groups=None (default) still works as before."""
        df, X, y = _make_data(n=50)
        step = StepSelectBlockPermutation(
            outcome="y",
            feature_groups=None,
            block_size=5,
            n_repeats=3,
            random_state=0,
        )
        step.prep(df)
        assert step._selected_features is not None
        assert step._resolved_groups is not None
        # Each resolved group is a singleton
        for grp_cols in step._resolved_groups.values():
            assert len(grp_cols) == 1


# ---------------------------------------------------------------------------
# Fix 6a: fdr_method and alpha
# ---------------------------------------------------------------------------


class TestFDRMethod:

    def test_fdr_method_default_is_by(self):
        """Default fdr_method should be 'by'."""
        step = StepSelectBlockPermutation(outcome="y")
        assert step.fdr_method == "by"

    def test_fdr_method_bh_accepted(self):
        """fdr_method='bh' constructs OK."""
        step = StepSelectBlockPermutation(outcome="y", fdr_method="bh")
        assert step.fdr_method == "bh"

    def test_fdr_method_none_accepted(self):
        """fdr_method=None disables FDR (backward compat)."""
        step = StepSelectBlockPermutation(outcome="y", fdr_method=None)
        assert step.fdr_method is None

    def test_fdr_method_invalid_raises(self):
        """fdr_method='bonferroni' raises ValueError."""
        with pytest.raises(ValueError, match="fdr_method must be"):
            StepSelectBlockPermutation(outcome="y", fdr_method="bonferroni")

    def test_alpha_default_is_point_10(self):
        """Default alpha should be 0.10."""
        step = StepSelectBlockPermutation(outcome="y")
        assert step.alpha == pytest.approx(0.10)

    def test_alpha_custom_accepted(self):
        """Custom alpha=0.05 constructs OK."""
        step = StepSelectBlockPermutation(outcome="y", alpha=0.05)
        assert step.alpha == pytest.approx(0.05)

    def test_alpha_invalid_raises(self):
        """alpha=1.5 raises ValueError."""
        with pytest.raises(ValueError, match="alpha must be in"):
            StepSelectBlockPermutation(outcome="y", alpha=1.5)

    def test_alpha_zero_raises(self):
        """alpha=0.0 raises ValueError (must be > 0)."""
        with pytest.raises(ValueError, match="alpha must be in"):
            StepSelectBlockPermutation(outcome="y", alpha=0.0)

    def test_fdr_none_does_not_set_pvalues(self):
        """When fdr_method=None, _pvalues remains None after prep()."""
        df, X, y = _make_data(n=50)
        step = StepSelectBlockPermutation(
            outcome="y",
            fdr_method=None,
            block_size=5,
            n_repeats=3,
            random_state=0,
        )
        step.prep(df)
        assert step._pvalues is None

    def test_fdr_by_sets_pvalues(self):
        """When fdr_method='by', _pvalues is a dict after prep()."""
        pytest.importorskip("statsmodels")
        df, X, y = _make_data(n=60)
        step = StepSelectBlockPermutation(
            outcome="y",
            fdr_method="by",
            alpha=0.10,
            block_size=5,
            n_repeats=5,
            random_state=0,
        )
        step.prep(df)
        assert step._pvalues is not None
        assert isinstance(step._pvalues, dict)
        # One p-value per group
        assert len(step._pvalues) == len(step._resolved_groups)
        # All p-values in [0, 1]
        for pval in step._pvalues.values():
            assert 0.0 <= pval <= 1.0

    def test_fdr_by_selects_features(self):
        """fdr_method='by' produces a valid non-empty selection."""
        pytest.importorskip("statsmodels")
        df, X, y = _make_data(n=60)
        step = StepSelectBlockPermutation(
            outcome="y",
            fdr_method="by",
            alpha=0.20,
            block_size=5,
            n_repeats=5,
            random_state=0,
        )
        step.prep(df)
        assert step._selected_features is not None
        assert len(step._selected_features) >= 1

    def test_fdr_none_threshold_unchanged(self):
        """With fdr_method=None, threshold-based selection still works."""
        df, X, y = _make_data(n=60)
        # Large threshold — should keep at least 1 (fallback)
        step = StepSelectBlockPermutation(
            outcome="y",
            fdr_method=None,
            threshold=1e6,
            block_size=5,
            n_repeats=3,
            random_state=0,
        )
        step.prep(df)
        assert len(step._selected_features) >= 1


# ---------------------------------------------------------------------------
# Fix 4: StepSelectPurgedBackgroundSHAP guard + use_partition_explainer
# ---------------------------------------------------------------------------


class TestPurgedSHAPFix4:

    def test_purged_shap_auto_raises(self):
        """feature_perturbation='auto' must raise ValueError."""
        with pytest.raises(ValueError, match="feature_perturbation='auto' is forbidden"):
            StepSelectPurgedBackgroundSHAP(
                outcome="y",
                feature_perturbation="auto",
            )

    def test_purged_shap_interventional_accepted(self):
        """feature_perturbation='interventional' (default) constructs OK."""
        step = StepSelectPurgedBackgroundSHAP(outcome="y")
        assert step.feature_perturbation == "interventional"

    def test_purged_shap_tree_path_dependent_accepted(self):
        """feature_perturbation='tree_path_dependent' constructs OK."""
        step = StepSelectPurgedBackgroundSHAP(
            outcome="y",
            feature_perturbation="tree_path_dependent",
        )
        assert step.feature_perturbation == "tree_path_dependent"

    def test_purged_shap_use_partition_explainer_accepted(self):
        """use_partition_explainer=True constructs OK."""
        step = StepSelectPurgedBackgroundSHAP(
            outcome="y",
            use_partition_explainer=True,
        )
        assert step.use_partition_explainer is True

    def test_purged_shap_use_partition_explainer_default_false(self):
        """Default use_partition_explainer=False (backward compat)."""
        step = StepSelectPurgedBackgroundSHAP(outcome="y")
        assert step.use_partition_explainer is False

    def test_purged_shap_invalid_perturbation_other_raises(self):
        """feature_perturbation='unknown' raises ValueError."""
        with pytest.raises(ValueError, match="feature_perturbation must be"):
            StepSelectPurgedBackgroundSHAP(
                outcome="y",
                feature_perturbation="unknown",
            )
