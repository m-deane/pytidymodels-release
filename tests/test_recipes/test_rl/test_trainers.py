"""Unit tests for offline trainers (BC / CQL / IQL)."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from py_recipes.rl.policies.mlp import MLPPolicy
from py_recipes.rl.replay_buffer import ReplayBuffer, Transition
from py_recipes.rl.trainers.factory import make_offline_trainer


def _make_buffer(n_features=6, n_transitions=80, seed=0):
    """
    Synthetic buffer where the optimal action is "flip if penalty > 0.5".

    Each transition has:
      - chromosome: random binary
      - per_feature_penalties: random uniform [0, 1]
      - action: chromosome ^ flip_mask, where flip_mask = penalty > 0.5
      - reward: number of correct flips - number of incorrect flips
    """
    rng = np.random.default_rng(seed)
    buf = ReplayBuffer(max_size=n_transitions)
    for _ in range(n_transitions):
        chrom = rng.integers(0, 2, size=n_features).astype(np.uint8)
        penalty = rng.random(n_features).astype(np.float32)
        good_flip = (penalty > 0.5).astype(np.uint8)
        # Mostly do the right thing, occasionally noisy.
        noise = rng.random(n_features) < 0.1
        flip = good_flip ^ noise.astype(np.uint8)
        action = (chrom ^ flip).astype(np.uint8)
        reward = float((flip == good_flip).sum() - (flip != good_flip).sum())
        buf.append(
            Transition(
                state={
                    "chromosome": chrom,
                    "per_feature_penalties": penalty,
                    "feature_importance": np.zeros(n_features, dtype=np.float32),
                    "generation": 0,
                    "generation_progress": 0.0,
                    "diversity_index": 0.5,
                    "mutation_rate": 0.1,
                },
                action=action,
                reward=reward,
                next_state={"chromosome": action},
                done=False,
                metadata={},
            )
        )
    return buf


@pytest.mark.parametrize("name", ["bc", "cql", "iql"])
def test_trainer_reduces_loss(name):
    buf = _make_buffer()
    policy = MLPPolicy(n_features=6, seed=0)
    trainer = make_offline_trainer(name, policy=policy, batch_size=16, lr=1e-2)
    result = trainer.fit(buf, epochs=20)
    assert len(result.losses) == 20
    assert result.reduced, (
        f"{name} trainer did not reduce loss: "
        f"start={result.losses[0]:.4f}, end={result.losses[-1]:.4f}"
    )


def test_factory_unknown_name_raises():
    policy = MLPPolicy(n_features=4, seed=0)
    with pytest.raises(ValueError):
        make_offline_trainer("not-a-trainer", policy=policy)


def test_factory_filters_unknown_kwargs():
    """CQL-only kwarg should be silently dropped when name='bc'."""
    policy = MLPPolicy(n_features=4, seed=0)
    trainer = make_offline_trainer("bc", policy=policy, cql_alpha=2.0, lr=1e-3)
    assert trainer.name == "bc"


def test_trainer_rejects_empty_buffer():
    policy = MLPPolicy(n_features=4, seed=0)
    trainer = make_offline_trainer("bc", policy=policy)
    with pytest.raises(ValueError):
        trainer.fit(ReplayBuffer(), epochs=1)


def test_trainer_rejects_zero_epochs():
    buf = _make_buffer(n_transitions=10)
    policy = MLPPolicy(n_features=6, seed=0)
    trainer = make_offline_trainer("bc", policy=policy)
    with pytest.raises(ValueError):
        trainer.fit(buf, epochs=0)


def test_trainer_requires_mlp_policy():
    """Trainers should reject non-MLP policies (defensive type check)."""
    from py_recipes.rl.policies.base import RandomFlipPolicy

    with pytest.raises(TypeError):
        make_offline_trainer("bc", policy=RandomFlipPolicy())
