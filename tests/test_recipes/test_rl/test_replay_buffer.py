"""Unit tests for ReplayBuffer + Transition."""

from __future__ import annotations

import numpy as np
import pytest

from py_recipes.rl.replay_buffer import ReplayBuffer, Transition


def _make_transition(n=4, reward=0.0, generation=0, with_optional=True):
    chrom = np.array([1, 0, 1, 0], dtype=np.uint8)[:n]
    state = {
        "chromosome": chrom,
        "mutation_rate": 0.1,
        "generation": generation,
        "generation_progress": generation / 10.0,
        "diversity_index": 0.4,
    }
    if with_optional:
        state["per_feature_penalties"] = np.zeros(n, dtype=np.float32)
        state["feature_importance"] = np.linspace(0, 1, n, dtype=np.float32)
    action = chrom.copy()
    action[0] = 1 - action[0]
    next_state = {"chromosome": action, "fitness": reward}
    return Transition(
        state=state,
        action=action,
        reward=reward,
        next_state=next_state,
        done=False,
        metadata={"parent_fitness": 0.5, "mutated_fitness": 0.5 + reward},
    )


def test_append_and_len():
    buf = ReplayBuffer(max_size=10)
    assert len(buf) == 0
    buf.append(_make_transition())
    assert len(buf) == 1


def test_record_convenience_constructor():
    buf = ReplayBuffer(max_size=10)
    chrom = np.array([1, 1, 0, 0], dtype=np.uint8)
    buf.record(
        state={"chromosome": chrom, "mutation_rate": 0.1, "generation": 0},
        action=chrom,
        reward=0.7,
        next_state={"chromosome": chrom},
    )
    assert len(buf) == 1
    assert buf[0].reward == 0.7


def test_max_size_eviction_is_fifo():
    buf = ReplayBuffer(max_size=3)
    for i in range(5):
        buf.append(_make_transition(reward=float(i), generation=i))
    assert len(buf) == 3
    rewards = [t.reward for t in buf]
    assert rewards == [2.0, 3.0, 4.0]


def test_sample_returns_correct_size():
    buf = ReplayBuffer(max_size=10)
    for i in range(5):
        buf.append(_make_transition(reward=float(i)))
    rng = np.random.default_rng(0)
    sampled = buf.sample(batch_size=3, rng=rng)
    assert len(sampled) == 3
    for t in sampled:
        assert isinstance(t, Transition)


def test_sample_from_empty_raises():
    with pytest.raises(ValueError):
        ReplayBuffer().sample(batch_size=1)


def test_invalid_max_size_raises():
    with pytest.raises(ValueError):
        ReplayBuffer(max_size=0)


def test_invalid_action_dtype_or_shape():
    with pytest.raises(ValueError):
        Transition(
            state={"chromosome": np.zeros(3, dtype=np.uint8)},
            action=np.zeros((2, 3), dtype=np.uint8),
            reward=0.0,
            next_state={"chromosome": np.zeros(3, dtype=np.uint8)},
            done=False,
        )


def test_state_must_have_chromosome():
    with pytest.raises(KeyError):
        Transition(
            state={"foo": 1},
            action=np.zeros(3, dtype=np.uint8),
            reward=0.0,
            next_state={"chromosome": np.zeros(3, dtype=np.uint8)},
            done=False,
        )


def test_to_arrays_shapes_and_keys():
    buf = ReplayBuffer(max_size=10)
    for i in range(4):
        buf.append(_make_transition(reward=float(i), generation=i))
    arrays = buf.to_arrays()
    expected_keys = {
        "chromosome",
        "action",
        "next_chromosome",
        "reward",
        "done",
        "flip",
        "per_feature_penalty",
        "feature_importance",
        "generation_progress",
        "diversity_index",
        "mutation_rate",
    }
    assert set(arrays) == expected_keys
    assert arrays["chromosome"].shape == (4, 4)
    assert arrays["flip"].shape == (4, 4)
    assert arrays["reward"].shape == (4,)


def test_to_arrays_handles_missing_optional_fields():
    buf = ReplayBuffer(max_size=10)
    for i in range(2):
        buf.append(_make_transition(with_optional=False))
    arrays = buf.to_arrays()
    # Optional fields should default to zeros.
    assert (arrays["per_feature_penalty"] == 0).all()
    assert (arrays["feature_importance"] == 0).all()


def test_snapshot_is_independent_copy():
    buf = ReplayBuffer(max_size=10)
    buf.append(_make_transition(reward=1.0))
    snap = buf.snapshot()
    snap[0].reward = 999.0  # mutate the snapshot
    assert buf[0].reward == 1.0  # original untouched


def test_clear_resets_buffer():
    buf = ReplayBuffer(max_size=10)
    for _ in range(3):
        buf.append(_make_transition())
    buf.clear()
    assert len(buf) == 0
