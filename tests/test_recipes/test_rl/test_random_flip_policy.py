"""Tests for the no-torch RandomFlipPolicy reference implementation."""

from __future__ import annotations

import numpy as np
import pytest

from py_recipes.rl.policies.base import RandomFlipPolicy, RLMutationPolicy, state_dict_safe


@pytest.fixture
def context():
    return {
        "n_features": 6,
        "mandatory_indices": [0],
        "forbidden_indices": [5],
        "max_features": 4,
        "mutation_rate": 1.0,  # always flip eligible bits
        "generation": 0,
        "generation_progress": 0.0,
        "diversity_index": 0.5,
    }


def test_satisfies_protocol():
    assert isinstance(RandomFlipPolicy(), RLMutationPolicy)


def test_mandatory_and_forbidden_skipped(context):
    chrom = np.array([1, 0, 1, 0, 1, 0], dtype=np.uint8)
    out = RandomFlipPolicy().predict_mutation(chrom, context, np.random.default_rng(0))
    assert out[0] == chrom[0]  # mandatory not flipped
    assert out[5] == chrom[5]  # forbidden not flipped


def test_zero_rate_is_identity():
    chrom = np.array([1, 1, 0, 0, 1, 0], dtype=np.uint8)
    ctx = {
        "n_features": 6,
        "mandatory_indices": [],
        "forbidden_indices": [],
        "max_features": None,
        "mutation_rate": 0.0,
        "generation": 0,
    }
    out = RandomFlipPolicy().predict_mutation(chrom, ctx, np.random.default_rng(0))
    np.testing.assert_array_equal(out, chrom)


def test_state_dict_safe_default_for_stateless():
    """state_dict_safe() returns {} for policies without their own implementation."""
    assert state_dict_safe(RandomFlipPolicy()) == {}
