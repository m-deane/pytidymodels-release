"""
Tests for NestedWorkflowFit.sensitivity().

Validates:
- Per-group rows are tagged with a 'group' column
- Each group's dominant feature is correctly identified
- Aggregate row is appended for aggregation-friendly methods
- Morris does NOT append an aggregate row
"""

import numpy as np
import pandas as pd
import pytest

from py_sensitivity import SensitivityResult


@pytest.fixture
def grouped_data():
    """
    Build a dataset with 3 groups where each group has a different
    dominant feature:
      - Group A: y = 5*x1 + 0*x2 + 0*x3 (x1 dominates)
      - Group B: y = 0*x1 + 5*x2 + 0*x3 (x2 dominates)
      - Group C: y = 0*x1 + 0*x2 + 5*x3 (x3 dominates)
    """
    rng = np.random.default_rng(42)
    frames = []
    for group, (a, b, c) in [("A", (5, 0, 0)), ("B", (0, 5, 0)), ("C", (0, 0, 5))]:
        n = 80
        x1 = rng.standard_normal(n)
        x2 = rng.standard_normal(n)
        x3 = rng.standard_normal(n)
        y = a * x1 + b * x2 + c * x3 + 0.2 * rng.standard_normal(n)
        frames.append(pd.DataFrame({"group_id": group, "y": y, "x1": x1, "x2": x2, "x3": x3}))
    return pd.concat(frames, ignore_index=True)


@pytest.fixture
def nested_fit(grouped_data):
    from py_parsnip import linear_reg
    from py_workflows import workflow

    spec = linear_reg().set_engine("sklearn")
    wf = workflow().add_formula("y ~ x1 + x2 + x3").add_model(spec)
    return wf.fit_nested(grouped_data, group_col="group_id")


class TestNestedPFI:
    """PFI on a nested fit should correctly identify per-group dominants."""

    def test_returns_sensitivity_result(self, nested_fit, grouped_data):
        result = nested_fit.sensitivity(grouped_data, method="pfi", n_repeats=3)
        assert isinstance(result, SensitivityResult)

    def test_has_group_column(self, nested_fit, grouped_data):
        result = nested_fit.sensitivity(grouped_data, method="pfi", n_repeats=3)
        assert "group" in result.scores.columns

    def test_all_groups_present(self, nested_fit, grouped_data):
        result = nested_fit.sensitivity(grouped_data, method="pfi", n_repeats=3)
        groups = set(result.scores["group"].dropna().unique())
        # Should have A, B, C plus the aggregate
        assert {"A", "B", "C"}.issubset(groups)

    def test_per_group_dominant_feature(self, nested_fit, grouped_data):
        result = nested_fit.sensitivity(grouped_data, method="pfi", n_repeats=10, random_state=42)
        # For each group, the feature with the highest importance should
        # match the construction:
        # A -> x1, B -> x2, C -> x3
        expected_dominant = {"A": "x1", "B": "x2", "C": "x3"}
        for group, expected in expected_dominant.items():
            sub = result.scores[result.scores["group"] == group]
            sub = sub.sort_values("importance", ascending=False)
            actual = sub.iloc[0]["feature"]
            assert actual == expected, f"Group {group}: expected {expected}, got {actual}"

    def test_aggregate_row_present(self, nested_fit, grouped_data):
        result = nested_fit.sensitivity(grouped_data, method="pfi", n_repeats=3)
        aggregate_rows = result.scores[result.scores["group"] == "__aggregate__"]
        # One aggregate row per feature
        assert len(aggregate_rows) == 3
        assert set(aggregate_rows["feature"]) == {"x1", "x2", "x3"}


class TestNestedALE:
    """ALE on a nested fit should produce per-group curves."""

    def test_ale_nested_curves(self, nested_fit, grouped_data):
        result = nested_fit.sensitivity(grouped_data, method="ale", variables=["x1"], n_bins=5)
        assert result.curves is not None
        # Each group should have curves tagged with its group id
        for group in ["A", "B", "C"]:
            group_curves = result.curves[result.curves["group"] == group]
            assert len(group_curves) > 0, f"No curves for group {group}"


class TestMorrisNoAggregate:
    """Morris should NOT append an aggregate row."""

    def test_morris_skips_aggregate(self, nested_fit, grouped_data):
        pytest.importorskip("SALib")
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = nested_fit.sensitivity(
                grouped_data,
                method="morris",
                n_trajectories=4,
                morris_levels=4,
            )
        aggregate_rows = result.scores[result.scores["group"] == "__aggregate__"]
        assert len(aggregate_rows) == 0


class TestByGroupFlag:
    """by_group=False passes the full data to each group fit."""

    def test_by_group_false_still_runs(self, nested_fit, grouped_data):
        result = nested_fit.sensitivity(grouped_data, method="pfi", n_repeats=3, by_group=False)
        # Each group fit sees the full dataset; the result still has a
        # group column with group IDs.
        groups = set(result.scores["group"].dropna().unique())
        assert {"A", "B", "C"}.issubset(groups)
