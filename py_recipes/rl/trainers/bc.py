"""
Behavioral Cloning trainer (decision §3 — debugging baseline).

Trains the policy to predict the historical flip decision conditional
on state, using reward as a sample weight. Cheap, well-understood, and
useful for sanity-checking the rest of the RL stack.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from py_recipes.rl.policies.mlp import MLPPolicy
from py_recipes.rl.replay_buffer import ReplayBuffer
from py_recipes.rl.trainers.base import TrainResult, buffer_to_tensors


class BCTrainer:
    """Reward-weighted behavioral cloning."""

    name = "bc"

    def __init__(
        self, policy: MLPPolicy, lr: float = 1e-3, batch_size: int = 64, weight_decay: float = 0.0
    ):
        if not isinstance(policy, MLPPolicy):
            raise TypeError("BCTrainer requires an MLPPolicy")
        self.policy = policy
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.weight_decay = float(weight_decay)

    def fit(self, buffer: ReplayBuffer, epochs: int = 10) -> TrainResult:
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}")
        if len(buffer) == 0:
            raise ValueError("cannot train on empty replay buffer")

        device = self.policy.device
        inputs, flips, rewards = buffer_to_tensors(buffer, device)

        # Reward-weighted: shift to non-negative, normalise to mean 1.
        w = rewards - rewards.min()
        w = w / (w.mean() + 1e-8) if w.mean() > 0 else torch.ones_like(w)

        dataset = TensorDataset(inputs, flips, w)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optim = torch.optim.Adam(
            self.policy.network.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        self.policy.network.train()
        result = TrainResult()
        try:
            for _ in range(epochs):
                epoch_loss = 0.0
                n_batches = 0
                for x, y, weight in loader:
                    optim.zero_grad()
                    logits = self.policy.network.net(x).squeeze(-1)
                    loss = F.binary_cross_entropy_with_logits(
                        logits, y, weight=weight, reduction="mean"
                    )
                    loss.backward()
                    optim.step()
                    epoch_loss += float(loss.item())
                    n_batches += 1
                result.losses.append(epoch_loss / max(n_batches, 1))
        finally:
            self.policy.network.eval()
        return result
