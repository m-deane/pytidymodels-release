"""Unit tests for MLPPolicy."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from py_recipes.rl.policies.mlp import MLPPolicy


@pytest.fixture
def context():
    n = 8
    return {
        "n_features": n,
        "mandatory_indices": [0],
        "forbidden_indices": [7],
        "max_features": 5,
        "mutation_rate": 0.2,
        "generation": 3,
        "generation_progress": 0.3,
        "diversity_index": 0.6,
        "per_feature_penalties": np.zeros(n, dtype=np.float32),
        "feature_importance": np.linspace(0, 1, n, dtype=np.float32),
    }


def test_forward_returns_correct_shape_and_dtype(context):
    policy = MLPPolicy(n_features=context["n_features"], seed=0)
    chrom = np.array([1, 0, 1, 0, 0, 1, 0, 0], dtype=np.uint8)
    out = policy.predict_mutation(chrom, context, np.random.default_rng(0))
    assert out.shape == chrom.shape
    assert out.dtype == np.uint8


def test_mandatory_and_forbidden_are_respected(context):
    policy = MLPPolicy(n_features=context["n_features"], seed=0)
    chrom = np.array([1, 1, 1, 1, 1, 1, 1, 0], dtype=np.uint8)
    rng = np.random.default_rng(1)
    out = policy.predict_mutation(chrom, context, rng)
    assert out[context["mandatory_indices"][0]] == 1
    assert out[context["forbidden_indices"][0]] == 0


def test_seed_determinism(context):
    """Same policy seed + same rng seed -> same output."""
    chrom = np.array([0, 1, 0, 1, 0, 1, 0, 0], dtype=np.uint8)
    policy_a = MLPPolicy(n_features=context["n_features"], seed=42)
    policy_b = MLPPolicy(n_features=context["n_features"], seed=42)
    out_a = policy_a.predict_mutation(chrom, context, np.random.default_rng(7))
    out_b = policy_b.predict_mutation(chrom, context, np.random.default_rng(7))
    np.testing.assert_array_equal(out_a, out_b)


def test_different_policy_seeds_can_diverge(context):
    chrom = np.array([0, 1, 0, 1, 0, 1, 0, 0], dtype=np.uint8)
    rng_seed = 7
    out_a = MLPPolicy(n_features=context["n_features"], seed=1).predict_mutation(
        chrom, context, np.random.default_rng(rng_seed)
    )
    out_b = MLPPolicy(n_features=context["n_features"], seed=99).predict_mutation(
        chrom, context, np.random.default_rng(rng_seed)
    )
    # Not strictly required to differ, but with random init they almost always do.
    assert not (np.array_equal(out_a, out_b) and np.array_equal(out_a, chrom))


def test_pickle_round_trip_preserves_outputs(context):
    chrom = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
    policy = MLPPolicy(n_features=context["n_features"], seed=11)
    blob = pickle.dumps(policy)
    restored: MLPPolicy = pickle.loads(blob)
    out_a = policy.predict_mutation(chrom, context, np.random.default_rng(3))
    out_b = restored.predict_mutation(chrom, context, np.random.default_rng(3))
    np.testing.assert_array_equal(out_a, out_b)


def test_flip_probs_in_unit_interval(context):
    policy = MLPPolicy(n_features=context["n_features"], seed=0)
    chrom = np.zeros(context["n_features"], dtype=np.uint8)
    probs = policy.flip_probs(chrom, context)
    assert probs.shape == (context["n_features"],)
    assert (probs >= 0).all() and (probs <= 1).all()


def test_invalid_n_features_raises():
    with pytest.raises(ValueError):
        MLPPolicy(n_features=0)


def test_chromosome_width_mismatch_raises(context):
    policy = MLPPolicy(n_features=context["n_features"], seed=0)
    bad = np.zeros(context["n_features"] + 1, dtype=np.uint8)
    with pytest.raises(ValueError):
        policy.predict_mutation(bad, context, np.random.default_rng(0))


def test_state_dict_safe_round_trip(context):
    """Direct state_dict_safe / load_state_dict_safe round-trip."""
    policy = MLPPolicy(n_features=context["n_features"], seed=5)
    state = policy.state_dict_safe()
    assert state["api_version"] == policy.api_version
    fresh = MLPPolicy(n_features=context["n_features"], seed=99)
    fresh.load_state_dict_safe(state)
    chrom = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
    out_orig = policy.predict_mutation(chrom, context, np.random.default_rng(2))
    out_fresh = fresh.predict_mutation(chrom, context, np.random.default_rng(2))
    np.testing.assert_array_equal(out_orig, out_fresh)


def test_load_state_dict_safe_rejects_version_mismatch(context):
    policy = MLPPolicy(n_features=context["n_features"], seed=0)
    state = policy.state_dict_safe()
    state["api_version"] = 999
    with pytest.raises(ValueError):
        policy.load_state_dict_safe(state)
