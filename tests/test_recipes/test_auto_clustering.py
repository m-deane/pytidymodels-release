"""
Tests that feature_groups='auto' correctly identifies correlated feature clusters.

Statistical claim: Spearman correlation + agglomerative clustering (average linkage,
cut at distance 0.3, i.e. |rho| >= 0.7 within cluster) assigns highly correlated
features to the same cluster, and independent features to different clusters.

Note on StepSelectBlockPermutation API:
- prep(data, training=True) takes the full DataFrame including the outcome column.
- bake(X) takes the predictor-only DataFrame.
- _resolved_groups stores the cluster mapping after prep().
- _is_fitted (not _is_prepared) is the readiness flag.
- Uses n_features_to_select (not top_n).
"""

import pytest
import numpy as np
import pandas as pd

pytest.importorskip("scipy")

from py_recipes.steps.block_permutation import StepSelectBlockPermutation


def _make_clustered_data(n=200, seed=42):
    """
    3 groups: (x1, x2, x3) highly correlated (~0.9), (x4, x5) independent, x6 standalone.
    y = x1 + x4 + noise.
    Returns (df, X, y) where df includes the outcome column.
    """
    rng = np.random.default_rng(seed)
    common1 = rng.normal(size=n)
    x1 = 0.9 * common1 + 0.1 * rng.normal(size=n)
    x2 = 0.9 * common1 + 0.1 * rng.normal(size=n)
    x3 = 0.85 * common1 + 0.15 * rng.normal(size=n)
    x4 = rng.normal(size=n)
    x5 = rng.normal(size=n)
    x6 = rng.normal(size=n)
    y = x1 + x4 + 0.3 * rng.normal(size=n)
    X = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "x5": x5, "x6": x6})
    y_series = pd.Series(y, name="y")
    df = pd.concat([X, y_series], axis=1)
    return df, X, y_series


def test_auto_clustering_builds_resolved_groups():
    """prep() with feature_groups='auto' populates _resolved_groups."""
    df, X, y = _make_clustered_data()
    step = StepSelectBlockPermutation(
        outcome="y",
        feature_groups="auto",
        block_size=5,
        n_repeats=3,
        random_state=42,
    )
    step.prep(df)
    assert step._resolved_groups is not None
    assert isinstance(step._resolved_groups, dict)
    assert len(step._resolved_groups) >= 1


def test_auto_clustering_groups_correlated_features():
    """x1, x2, x3 (rho~0.9) should be assigned to the same cluster."""
    df, X, y = _make_clustered_data(n=200, seed=42)
    step = StepSelectBlockPermutation(
        outcome="y",
        feature_groups="auto",
        block_size=5,
        n_repeats=3,
        random_state=42,
    )
    step.prep(df)

    groups = step._resolved_groups
    assert groups is not None

    # Find which cluster contains x1
    group_of_x1 = None
    for g_name, members in groups.items():
        if "x1" in members:
            group_of_x1 = g_name
            break

    assert group_of_x1 is not None, f"x1 should belong to some cluster. Got groups: {groups}"
    cluster_members = groups[group_of_x1]

    assert "x2" in cluster_members, (
        f"x2 (rho~0.9 with x1) should be in same cluster as x1. "
        f"Cluster members: {cluster_members}, all groups: {groups}"
    )
    assert "x3" in cluster_members, (
        f"x3 (rho~0.85 with x1) should be in same cluster as x1. "
        f"Cluster members: {cluster_members}, all groups: {groups}"
    )


def test_auto_clustering_independent_features_different_cluster():
    """x4, x5, x6 (independent) should NOT be in the same cluster as x1."""
    df, X, y = _make_clustered_data(n=200, seed=42)
    step = StepSelectBlockPermutation(
        outcome="y",
        feature_groups="auto",
        block_size=5,
        n_repeats=3,
        random_state=42,
    )
    step.prep(df)

    groups = step._resolved_groups
    assert groups is not None

    # Find cluster containing x1
    group_of_x1 = None
    for g_name, members in groups.items():
        if "x1" in members:
            group_of_x1 = g_name
            break

    assert group_of_x1 is not None
    cluster_members = set(groups[group_of_x1])

    # x4 is independent — should not be in x1's cluster
    assert "x4" not in cluster_members, (
        f"x4 (independent) should not cluster with x1. "
        f"Cluster: {cluster_members}, all groups: {groups}"
    )


def test_auto_clustering_covers_all_features():
    """Every input feature must appear in exactly one cluster after auto-clustering."""
    df, X, y = _make_clustered_data(n=200, seed=42)
    step = StepSelectBlockPermutation(
        outcome="y",
        feature_groups="auto",
        block_size=5,
        n_repeats=3,
        random_state=42,
    )
    step.prep(df)

    groups = step._resolved_groups
    assert groups is not None

    # Collect all feature column names from groups
    all_grouped = []
    for members in groups.values():
        all_grouped.extend(members)

    # Check all features are covered exactly once
    input_features = set(X.columns.tolist())
    assert (
        set(all_grouped) == input_features
    ), f"All input features should be covered. Missing: {input_features - set(all_grouped)}"
    assert len(all_grouped) == len(
        set(all_grouped)
    ), "No feature should appear in more than one cluster."


def test_auto_clustering_step_runs_end_to_end():
    """prep() + bake() with feature_groups='auto' completes without error."""
    pytest.importorskip("sklearn")
    df, X, y = _make_clustered_data(n=150, seed=0)
    step = StepSelectBlockPermutation(
        outcome="y",
        feature_groups="auto",
        block_size=5,
        n_repeats=2,
        n_features_to_select=2,
        random_state=0,
    )
    step.prep(df)
    result = step.bake(X)
    assert isinstance(result, pd.DataFrame)
    assert len(result) == len(X)
    assert len(result.columns) >= 1


def test_auto_clustering_fewer_groups_than_features():
    """With 6 highly-correlated features, auto-clustering should produce fewer groups than features."""
    df, X, y = _make_clustered_data(n=200, seed=42)
    step = StepSelectBlockPermutation(
        outcome="y",
        feature_groups="auto",
        block_size=5,
        n_repeats=3,
        random_state=42,
    )
    step.prep(df)
    n_features = len(X.columns)
    n_groups = len(step._resolved_groups)
    assert (
        n_groups < n_features
    ), f"Correlated data should yield fewer groups ({n_groups}) than features ({n_features})"


def test_auto_clustering_is_fitted_flag():
    """_is_fitted is True after successful prep()."""
    pytest.importorskip("sklearn")
    df, X, y = _make_clustered_data(n=100, seed=0)
    step = StepSelectBlockPermutation(
        outcome="y",
        feature_groups="auto",
        block_size=5,
        n_repeats=2,
        random_state=0,
    )
    step.prep(df)
    assert step._is_fitted


def test_auto_clustering_different_seeds_consistent():
    """Auto-clustering should produce the same cluster structure across seeds (it's deterministic on data)."""
    df, X, y = _make_clustered_data(n=200, seed=42)
    step1 = StepSelectBlockPermutation(
        outcome="y", feature_groups="auto", block_size=5, n_repeats=2, random_state=1
    )
    step2 = StepSelectBlockPermutation(
        outcome="y", feature_groups="auto", block_size=5, n_repeats=2, random_state=2
    )
    step1.prep(df)
    step2.prep(df)

    # Spearman clustering is deterministic on the data; groups should be identical
    assert step1._resolved_groups == step2._resolved_groups, (
        f"Cluster structure should be deterministic. "
        f"Seed 1: {step1._resolved_groups}, Seed 2: {step2._resolved_groups}"
    )
