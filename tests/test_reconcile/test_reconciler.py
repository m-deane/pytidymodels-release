"""Tests for the reconcile() API function and ReconciliationResults."""

import numpy as np
import pandas as pd
import pytest

from py_reconcile.hierarchy import HierarchySpec
from py_reconcile.methods import BottomUp, MinTrace, OptimalCombination, TopDown
from py_reconcile.reconciler import reconcile
from py_reconcile.results import ReconciliationResults


@pytest.fixture
def hierarchy():
    """Simple hierarchy: Total -> A, B."""
    S = np.array(
        [
            [1, 1],
            [1, 0],
            [0, 1],
        ]
    )
    return HierarchySpec.from_matrix(
        S,
        names=["Total", "A", "B"],
        bottom_names=["A", "B"],
        levels=["total", "item"],
        level_map={"total": ["Total"], "item": ["A", "B"]},
    )


@pytest.fixture
def group_hierarchy():
    """Hierarchy from groups: Total -> East, West -> S1, S2, S3, S4."""
    data = pd.DataFrame(
        {
            "region": ["East", "East", "West", "West"],
            "store": ["S1", "S2", "S3", "S4"],
        }
    )
    return HierarchySpec.from_groups(data, levels=["region", "store"])


@pytest.fixture
def base_forecasts_df(hierarchy):
    """DataFrame of incoherent base forecasts."""
    return pd.DataFrame(
        {
            "Total": [100.0, 110.0, 120.0],
            "A": [55.0, 60.0, 65.0],
            "B": [50.0, 55.0, 60.0],
        }
    )


@pytest.fixture
def truth_df(hierarchy):
    """DataFrame of actual values."""
    return pd.DataFrame(
        {
            "Total": [105.0, 112.0, 118.0],
            "A": [58.0, 62.0, 63.0],
            "B": [47.0, 50.0, 55.0],
        }
    )


class TestReconcileBasic:
    """Tests for the reconcile() function."""

    def test_reconcile_basic(self, hierarchy, base_forecasts_df):
        """Basic reconcile call returns ReconciliationResults."""
        result = reconcile(base_forecasts_df, hierarchy, BottomUp())

        assert isinstance(result, ReconciliationResults)
        assert result.method == "bottom_up"
        assert result.coherence_check()

    def test_reconcile_with_dataframe_input(self, hierarchy, base_forecasts_df):
        """reconcile works with DataFrame input."""
        result = reconcile(base_forecasts_df, hierarchy, MinTrace("ols"))

        assert isinstance(result.forecasts, pd.DataFrame)
        assert list(result.forecasts.columns) == list(hierarchy.names)
        assert len(result.forecasts) == len(base_forecasts_df)
        assert result.coherence_check()

    def test_reconcile_comparison_multiple_methods(self, hierarchy, base_forecasts_df):
        """reconcile with list of methods returns list of results."""
        methods = [BottomUp(), MinTrace("ols"), TopDown()]
        results = reconcile(base_forecasts_df, hierarchy, methods)

        assert isinstance(results, list)
        assert len(results) == 3
        for r in results:
            assert isinstance(r, ReconciliationResults)
            assert r.coherence_check()

    def test_reconcile_coherence_verification(self, hierarchy, base_forecasts_df):
        """Reconciled forecasts pass coherence check."""
        result = reconcile(base_forecasts_df, hierarchy, MinTrace("ols"))
        assert result.coherence_check() is True

    def test_reconcile_with_residuals(self, hierarchy, base_forecasts_df):
        """reconcile passes residuals to WLS method."""
        rng = np.random.RandomState(42)
        residuals_df = pd.DataFrame({name: rng.randn(20) for name in hierarchy.names})

        result = reconcile(
            base_forecasts_df,
            hierarchy,
            MinTrace("wls"),
            residuals=residuals_df,
        )
        assert result.coherence_check()

    def test_reconcile_invalid_inputs(self, hierarchy):
        """reconcile raises on missing columns."""
        bad_df = pd.DataFrame({"X": [1, 2], "Y": [3, 4]})
        with pytest.raises(ValueError, match="missing columns"):
            reconcile(bad_df, hierarchy, BottomUp())

    def test_reconcile_single_bottom_series(self):
        """reconcile works with a single bottom series (trivial hierarchy)."""
        S = np.array([[1], [1]])
        spec = HierarchySpec.from_matrix(
            S,
            names=["Total", "Only"],
            bottom_names=["Only"],
            levels=["total", "item"],
            level_map={"total": ["Total"], "item": ["Only"]},
        )
        base_df = pd.DataFrame({"Total": [100.0], "Only": [95.0]})
        result = reconcile(base_df, spec, BottomUp())
        assert result.coherence_check()
        # With single bottom series, total must equal bottom
        assert result.forecasts["Total"].values[0] == pytest.approx(
            result.forecasts["Only"].values[0]
        )


class TestReconciliationResults:
    """Tests for ReconciliationResults."""

    def test_collect_metrics(self, hierarchy, base_forecasts_df, truth_df):
        """collect_metrics evaluates per-series metrics."""
        result = reconcile(base_forecasts_df, hierarchy, BottomUp())
        metrics_df = result.collect_metrics(truth=truth_df)

        assert isinstance(metrics_df, pd.DataFrame)
        assert "level" in metrics_df.columns
        assert "series" in metrics_df.columns
        assert "metric" in metrics_df.columns
        assert "value" in metrics_df.columns
        # Default metrics: _rmse and _mae
        assert len(metrics_df) > 0

    def test_collect_metrics_requires_truth(self, hierarchy, base_forecasts_df):
        """collect_metrics raises without truth."""
        result = reconcile(base_forecasts_df, hierarchy, BottomUp())
        with pytest.raises(ValueError, match="truth"):
            result.collect_metrics()

    def test_level_summary(self, hierarchy, base_forecasts_df, truth_df):
        """level_summary returns per-level aggregated metrics."""
        result = reconcile(base_forecasts_df, hierarchy, BottomUp())
        summary = result.level_summary(truth=truth_df)

        assert isinstance(summary, pd.DataFrame)
        assert "level" in summary.columns
        assert "mean_value" in summary.columns

    def test_base_forecasts_stored(self, hierarchy, base_forecasts_df):
        """ReconciliationResults stores original base forecasts."""
        result = reconcile(base_forecasts_df, hierarchy, BottomUp())
        pd.testing.assert_frame_equal(result.base_forecasts, base_forecasts_df)


class TestIntegrationWithGroupHierarchy:
    """Integration tests with from_groups hierarchy."""

    def test_reconcile_group_hierarchy(self, group_hierarchy):
        """reconcile works with from_groups hierarchy."""
        # Create base forecasts
        base_df = pd.DataFrame(
            {
                name: np.random.RandomState(i).uniform(10, 100, size=5)
                for i, name in enumerate(group_hierarchy.names)
            }
        )

        result = reconcile(base_df, group_hierarchy, MinTrace("ols"))
        assert result.coherence_check()

    def test_reconcile_group_hierarchy_all_methods(self, group_hierarchy):
        """All methods work with from_groups hierarchy."""
        rng = np.random.RandomState(42)
        base_df = pd.DataFrame(
            {name: rng.uniform(10, 100, size=5) for name in group_hierarchy.names}
        )

        residuals_df = pd.DataFrame({name: rng.randn(30) for name in group_hierarchy.names})

        methods = [
            BottomUp(),
            TopDown(),
            MinTrace("ols"),
            MinTrace("wls"),
            OptimalCombination(),
        ]

        for method in methods:
            needs_res = isinstance(method, MinTrace) and method.variant == "wls"
            result = reconcile(
                base_df,
                group_hierarchy,
                method,
                residuals=residuals_df if needs_res else None,
            )
            assert result.coherence_check(), f"Failed coherence for {method.__class__.__name__}"


class TestIntegrationWithNestedWorkflow:
    """Integration test simulating NestedWorkflowFit pattern."""

    def test_reconcile_from_per_group_forecasts(self, group_hierarchy):
        """Simulate reconciling forecasts from nested workflow.

        This tests the pattern where we have per-group forecasts from
        a NestedWorkflowFit and want to reconcile them.
        """
        rng = np.random.RandomState(42)
        n_time = 10

        # Simulate per-group bottom-level forecasts (as a nested workflow would produce)
        bottom_forecasts = {}
        for name in group_hierarchy.bottom_names:
            bottom_forecasts[name] = rng.uniform(50, 200, size=n_time)

        # Aggregate to build base forecasts at all levels
        base_dict = {}
        for i, name in enumerate(group_hierarchy.names):
            row = group_hierarchy.S[i]
            vals = np.zeros(n_time)
            for j, bn in enumerate(group_hierarchy.bottom_names):
                vals += row[j] * bottom_forecasts[bn]
            # Add noise to make incoherent (simulating independent base forecasts)
            base_dict[name] = vals + rng.randn(n_time) * 5

        base_df = pd.DataFrame(base_dict)

        # Reconcile
        result = reconcile(base_df, group_hierarchy, MinTrace("ols"))
        assert result.coherence_check()
        assert isinstance(result.forecasts, pd.DataFrame)
        assert len(result.forecasts) == n_time
