"""
Replay buffer used during GA-with-RL exploration.

Schema mirrors §2.4 of the implementation plan.
"""

from __future__ import annotations

import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Mapping, Optional

import numpy as np


@dataclass
class Transition:
    """One mutation transition recorded during evolution."""

    state: Dict[str, Any]
    action: np.ndarray  # the mutated chromosome (uint8)
    reward: float
    next_state: Dict[str, Any]
    done: bool
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.action = np.asarray(self.action, dtype=np.uint8)
        if self.action.ndim != 1:
            raise ValueError(f"action must be 1-D, got shape {self.action.shape}")
        if not isinstance(self.reward, (int, float, np.floating)):
            raise TypeError(f"reward must be numeric, got {type(self.reward).__name__}")
        self.reward = float(self.reward)
        if "chromosome" not in self.state:
            raise KeyError("state must contain 'chromosome'")


class ReplayBuffer:
    """
    Bounded FIFO replay buffer.

    Parameters
    ----------
    max_size
        Maximum number of transitions to retain. When exceeded the
        oldest transition is dropped (FIFO).
    """

    def __init__(self, max_size: int = 10_000):
        if max_size <= 0:
            raise ValueError(f"max_size must be positive, got {max_size}")
        self.max_size = int(max_size)
        self._items: Deque[Transition] = deque(maxlen=self.max_size)

    # --- Population -----------------------------------------------------

    def append(self, transition: Transition) -> None:
        if not isinstance(transition, Transition):
            raise TypeError(f"expected Transition, got {type(transition).__name__}")
        self._items.append(transition)

    def record(
        self,
        *,
        state: Mapping[str, Any],
        action: np.ndarray,
        reward: float,
        next_state: Mapping[str, Any],
        done: bool = False,
        metadata: Optional[Mapping[str, Any]] = None,
    ) -> None:
        """Convenience constructor + append. Used as a GA mutation callback."""
        self.append(
            Transition(
                state=dict(state),
                action=np.asarray(action, dtype=np.uint8),
                reward=float(reward),
                next_state=dict(next_state),
                done=bool(done),
                metadata=dict(metadata) if metadata else {},
            )
        )

    def extend(self, transitions) -> None:
        for t in transitions:
            self.append(t)

    def clear(self) -> None:
        self._items.clear()

    # --- Access ---------------------------------------------------------

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def __getitem__(self, idx: int) -> Transition:
        return list(self._items)[idx]

    def sample(
        self, batch_size: int, rng: Optional[np.random.Generator] = None
    ) -> List[Transition]:
        """Sample a batch with replacement; raises if buffer is empty."""
        if len(self._items) == 0:
            raise ValueError("cannot sample from empty buffer")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        gen = rng if rng is not None else np.random.default_rng()
        idxs = gen.integers(0, len(self._items), size=batch_size)
        items = list(self._items)
        return [items[int(i)] for i in idxs]

    # --- Utilities ------------------------------------------------------

    def to_arrays(self) -> Dict[str, np.ndarray]:
        """
        Stack transitions into homogeneous arrays for batch training.

        Returns a dict with keys ``chromosome``, ``action``,
        ``next_chromosome``, ``reward``, ``done``, ``flip``,
        ``per_feature_penalty``, ``feature_importance``,
        ``generation_progress``, ``diversity_index``, ``mutation_rate``.

        Per-call optional keys default to zeros / 0.0 if missing.
        """
        if len(self._items) == 0:
            raise ValueError("cannot stack an empty buffer")
        items = list(self._items)
        n_features = items[0].state["chromosome"].shape[0]

        def _vec(state: Mapping[str, Any], key: str) -> np.ndarray:
            v = state.get(key)
            if v is None:
                return np.zeros(n_features, dtype=np.float32)
            return np.asarray(v, dtype=np.float32).reshape(n_features)

        def _scalar(state: Mapping[str, Any], key: str, default: float = 0.0) -> float:
            v = state.get(key)
            return float(v) if v is not None else default

        chromosomes = np.stack([t.state["chromosome"].astype(np.uint8) for t in items])
        actions = np.stack([t.action.astype(np.uint8) for t in items])
        next_chrom = np.stack(
            [t.next_state.get("chromosome", t.action).astype(np.uint8) for t in items]
        )
        rewards = np.array([t.reward for t in items], dtype=np.float32)
        dones = np.array([t.done for t in items], dtype=np.bool_)
        flips = (chromosomes ^ actions).astype(np.float32)

        penalties = np.stack([_vec(t.state, "per_feature_penalties") for t in items])
        importance = np.stack([_vec(t.state, "feature_importance") for t in items])
        gen_prog = np.array(
            [_scalar(t.state, "generation_progress") for t in items],
            dtype=np.float32,
        )
        diversity = np.array(
            [_scalar(t.state, "diversity_index", 0.5) for t in items],
            dtype=np.float32,
        )
        mut_rate = np.array([_scalar(t.state, "mutation_rate") for t in items], dtype=np.float32)

        return {
            "chromosome": chromosomes,
            "action": actions,
            "next_chromosome": next_chrom,
            "reward": rewards,
            "done": dones,
            "flip": flips,
            "per_feature_penalty": penalties,
            "feature_importance": importance,
            "generation_progress": gen_prog,
            "diversity_index": diversity,
            "mutation_rate": mut_rate,
        }

    def snapshot(self) -> List[Transition]:
        """Deep copy of the current contents (safe for persistence)."""
        return [copy.deepcopy(t) for t in self._items]
