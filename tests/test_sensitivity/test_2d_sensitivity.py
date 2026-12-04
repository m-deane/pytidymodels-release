"""
Tests for 2D PDP, 2D ALE, and H-statistic (Theme-C)
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from py_parsnip import linear_reg, boost_tree, rand_forest
from py_workflows import Workflow
from py_sensitivity.core import sensitivity
from py_sensitivity.h_statistic import h_statistic
from py_sensitivity.preprocess import PreprocessBridge

pytestmark = pytest.mark.slow


@pytest.fixture
def interaction_data():
    """Data with a known x1*x2 interaction term."""
    rng = np.random.RandomState(42)
    n = 200
    x1 = rng.uniform(0, 10, n)
    x2 = rng.uniform(0, 10, n)
    x3 = rng.uniform(0, 10, n)
    y = 3 * x1 + 2 * x2 + 5 * x1 * x2 + rng.normal(0, 1, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})


@pytest.fixture
def additive_data():
    """Data with NO interaction — purely additive."""
    rng = np.random.RandomState(42)
    n = 200
    x1 = rng.uniform(0, 10, n)
    x2 = rng.uniform(0, 10, n)
    y = 3 * x1 + 2 * x2 + rng.normal(0, 1, n)
    return pd.DataFrame({"y": y, "x1": x1, "x2": x2})


@pytest.fixture
def interaction_fit(interaction_data):
    """Boost tree fit on interaction data (can capture interactions)."""
    wf = Workflow().add_formula("y ~ x1 + x2 + x3").add_model(boost_tree(trees=100))
    return wf.fit(interaction_data)


@pytest.fixture
def additive_fit(additive_data):
    """Linear regression fit on additive data (no interactions)."""
    wf = Workflow().add_formula("y ~ x1 + x2").add_model(linear_reg())
    return wf.fit(additive_data)


class TestPDP2D:
    """Tests for 2D PDP engine."""

    def test_pdp_2d_returns_result(self, interaction_fit, interaction_data):
        result = sensitivity(
            interaction_fit,
            interaction_data,
            method="pdp_2d",
            target="y",
            variables=["x1", "x2", "x3"],
            grid_resolution=10,
            pairs=[("x1", "x2")],
        )
        assert result.method == "pdp_2d"
        assert result.scores is not None
        assert result.curves is not None

    def test_pdp_2d_curves_have_pair_columns(self, interaction_fit, interaction_data):
        result = sensitivity(
            interaction_fit,
            interaction_data,
            method="pdp_2d",
            target="y",
            variables=["x1", "x2"],
            grid_resolution=8,
            pairs=[("x1", "x2")],
        )
        curves = result.curves
        assert "feature_value" in curves.columns
        assert "feature_value_2" in curves.columns
        assert "feature_1" in curves.columns
        assert "feature_2" in curves.columns
        assert "effect" in curves.columns

    def test_pdp_2d_grid_size(self, interaction_fit, interaction_data):
        result = sensitivity(
            interaction_fit,
            interaction_data,
            method="pdp_2d",
            target="y",
            variables=["x1", "x2"],
            grid_resolution=5,
            pairs=[("x1", "x2")],
        )
        n_rows = len(result.curves)
        assert n_rows <= 5 * 5  # at most grid_resolution^2

    def test_pdp_2d_scores_have_importance(self, interaction_fit, interaction_data):
        result = sensitivity(
            interaction_fit,
            interaction_data,
            method="pdp_2d",
            target="y",
            variables=["x1", "x2"],
            grid_resolution=8,
            pairs=[("x1", "x2")],
        )
        assert "importance" in result.scores.columns
        assert result.scores["importance"].iloc[0] > 0


class TestALE2D:
    """Tests for 2D ALE engine."""

    def test_ale_2d_returns_result(self, interaction_fit, interaction_data):
        result = sensitivity(
            interaction_fit,
            interaction_data,
            method="ale_2d",
            target="y",
            variables=["x1", "x2", "x3"],
            n_bins=8,
            pairs=[("x1", "x2")],
        )
        assert result.method == "ale_2d"
        assert result.scores is not None
        assert result.curves is not None

    def test_ale_2d_curves_have_pair_columns(self, interaction_fit, interaction_data):
        result = sensitivity(
            interaction_fit,
            interaction_data,
            method="ale_2d",
            target="y",
            variables=["x1", "x2"],
            n_bins=8,
            pairs=[("x1", "x2")],
        )
        curves = result.curves
        assert "feature_value" in curves.columns
        assert "feature_value_2" in curves.columns
        assert "n_samples" in curves.columns

    def test_ale_2d_has_both_signs(self, interaction_fit, interaction_data):
        """2D ALE values should have both positive and negative effects."""
        result = sensitivity(
            interaction_fit,
            interaction_data,
            method="ale_2d",
            target="y",
            variables=["x1", "x2"],
            n_bins=8,
            pairs=[("x1", "x2")],
        )
        effects = result.curves["effect"].values
        assert (effects > 0).any(), "Expected some positive ALE effects"
        assert (effects < 0).any(), "Expected some negative ALE effects"


class TestALE2DSparseFeatureWarning:
    """
    Regression test: a feature pair too sparse to form ALE bins (< 3 bin
    edges on either axis) must warn and be skipped audibly, not silently
    dropped with `continue` and no diagnostic.
    """

    @pytest.fixture
    def sparse_pair_data(self):
        rng = np.random.RandomState(42)
        n = 200
        x1 = rng.uniform(0, 10, n)
        x2 = rng.uniform(0, 10, n)
        x3 = rng.randint(0, 2, n).astype(float)  # only 2 unique values -> too sparse for ALE bins
        y = 3 * x1 + 2 * x2 + 5 * x1 * x2 + 3 * x3 + rng.normal(0, 1, n)
        return pd.DataFrame({"y": y, "x1": x1, "x2": x2, "x3": x3})

    @pytest.fixture
    def sparse_pair_fit(self, sparse_pair_data):
        # sklearn-backed engine (not xgboost) -- avoids an unrelated,
        # pre-existing OMP/xgboost segfault in this environment.
        wf = (
            Workflow()
            .add_formula("y ~ x1 + x2 + x3")
            .add_model(rand_forest(trees=50).set_mode("regression"))
        )
        return wf.fit(sparse_pair_data)

    def test_ale_2d_warns_and_skips_sparse_pair(self, sparse_pair_fit, sparse_pair_data):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = sensitivity(
                sparse_pair_fit,
                sparse_pair_data,
                method="ale_2d",
                target="y",
                variables=["x1", "x2", "x3"],
                n_bins=8,
                pairs=[("x1", "x3")],
            )
        messages = [str(w.message) for w in caught]
        assert any(
            "x3" in m and "ALE" in m for m in messages
        ), f"Expected a sparse-feature ALE warning mentioning 'x3', got: {messages}"
        feature_pairs = set(result.scores["feature"]) if not result.scores.empty else set()
        assert "x1:x3" not in feature_pairs


class TestHStatistic:
    """Tests for Friedman's H-statistic."""

    def test_h_stat_detects_interaction(self, interaction_fit, interaction_data):
        """H² should be large for x1:x2 (strong interaction in data)."""
        bridge = PreprocessBridge(interaction_fit)
        result = h_statistic(
            interaction_fit,
            interaction_data,
            pairs=[("x1", "x2")],
            target="y",
            bridge=bridge,
            grid_resolution=10,
        )
        assert len(result) == 1
        h2 = result["h_squared"].iloc[0]
        assert h2 > 0.1, f"Expected large H² for interacting features, got {h2:.4f}"

    def test_h_stat_low_for_additive(self, additive_fit, additive_data):
        """H² should be near 0 for a purely additive linear model."""
        bridge = PreprocessBridge(additive_fit)
        result = h_statistic(
            additive_fit,
            additive_data,
            pairs=[("x1", "x2")],
            target="y",
            bridge=bridge,
            grid_resolution=10,
        )
        h2 = result["h_squared"].iloc[0]
        assert h2 < 0.1, f"Expected low H² for additive model, got {h2:.4f}"

    def test_h_stat_bounded_0_1(self, interaction_fit, interaction_data):
        """H² should be between 0 and 1."""
        bridge = PreprocessBridge(interaction_fit)
        result = h_statistic(
            interaction_fit,
            interaction_data,
            pairs=[("x1", "x2"), ("x1", "x3")],
            target="y",
            bridge=bridge,
            grid_resolution=8,
        )
        assert (result["h_squared"] >= 0).all()
        assert (result["h_squared"] <= 1).all()

    def test_h_stat_output_schema(self, interaction_fit, interaction_data):
        bridge = PreprocessBridge(interaction_fit)
        result = h_statistic(
            interaction_fit,
            interaction_data,
            pairs=[("x1", "x2")],
            target="y",
            bridge=bridge,
            grid_resolution=8,
        )
        assert "feature_1" in result.columns
        assert "feature_2" in result.columns
        assert "h_squared" in result.columns
        assert "h_stat" in result.columns
