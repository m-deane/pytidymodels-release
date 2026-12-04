"""
Implicit Q-Learning trainer (decision §3 — alternative to CQL).

Per-feature IQL with three heads:

    Q(s, a)  — Q-network (2 actions: no-flip, flip)
    V(s)     — value network (expectile regression)
    π(a|s)   — policy network (the MLPPolicy itself)

Updates follow Kostrikov et al. 2021:

    L_V  = expectile(τ) loss between Q_target(s, a_data) and V(s)
    L_Q  = (Q(s, a_data) - (r + γ V(s'))) ²
    L_π  = - exp((Q - V) / β).clip(0, max) * log π(a_data | s)

In our setup s == s' (one-step mutation), so the bootstrap V(s') is
just V on the same input. Simplification documented; works fine on
the synthetic gate.
"""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from py_recipes.rl.policies.mlp import MLPPolicy
from py_recipes.rl.replay_buffer import ReplayBuffer
from py_recipes.rl.trainers.base import TrainResult, _QHead, buffer_to_tensors


class _ValueHead(torch.nn.Module):
    def __init__(self, hidden_dims, n_input_channels):
        super().__init__()
        layers = []
        prev = n_input_channels
        for h in hidden_dims:
            layers.append(torch.nn.Linear(prev, h))
            layers.append(torch.nn.ReLU())
            prev = h
        layers.append(torch.nn.Linear(prev, 1))
        self.net = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _expectile_loss(diff: torch.Tensor, tau: float) -> torch.Tensor:
    weight = torch.where(diff >= 0, tau, 1.0 - tau)
    return (weight * diff.pow(2)).mean()


class IQLTrainer:
    """Per-feature Implicit Q-Learning."""

    name = "iql"

    def __init__(
        self,
        policy: MLPPolicy,
        lr: float = 1e-3,
        batch_size: int = 64,
        gamma: float = 0.95,
        expectile: float = 0.7,
        temperature: float = 3.0,
        target_update: int = 5,
    ):
        if not isinstance(policy, MLPPolicy):
            raise TypeError("IQLTrainer requires an MLPPolicy")
        if not 0.0 < expectile < 1.0:
            raise ValueError(f"expectile must be in (0, 1), got {expectile}")
        self.policy = policy
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.expectile = float(expectile)
        self.temperature = float(temperature)
        self.target_update = int(target_update)

        from py_recipes.rl.policies.mlp import N_INPUT_CHANNELS

        self.q_net = _QHead(hidden_dims=policy.hidden_dims).to(policy.device)
        self.q_target = deepcopy(self.q_net).to(policy.device)
        for p in self.q_target.parameters():
            p.requires_grad = False
        self.v_net = _ValueHead(policy.hidden_dims, N_INPUT_CHANNELS).to(policy.device)

    def fit(self, buffer: ReplayBuffer, epochs: int = 10) -> TrainResult:
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}")
        if len(buffer) == 0:
            raise ValueError("cannot train on empty replay buffer")

        device = self.policy.device
        inputs, flips, rewards = buffer_to_tensors(buffer, device)
        actions = flips.long()

        dataset = TensorDataset(inputs, actions, rewards)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        q_optim = torch.optim.Adam(self.q_net.parameters(), lr=self.lr)
        v_optim = torch.optim.Adam(self.v_net.parameters(), lr=self.lr)
        pi_optim = torch.optim.Adam(self.policy.network.parameters(), lr=self.lr)

        result = TrainResult()
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            for x, a, r in loader:
                # 1) V update (expectile regression toward Q_target(s, a_data))
                with torch.no_grad():
                    q_target_a = self.q_target(x).gather(1, a.unsqueeze(1)).squeeze(1)
                v = self.v_net(x)
                v_loss = _expectile_loss(q_target_a - v, self.expectile)
                v_optim.zero_grad()
                v_loss.backward()
                v_optim.step()

                # 2) Q update (TD target = r + γ V(s'))
                with torch.no_grad():
                    next_v = self.v_net(x)
                    td_target = r + self.gamma * next_v
                q_a = self.q_net(x).gather(1, a.unsqueeze(1)).squeeze(1)
                q_loss = F.smooth_l1_loss(q_a, td_target)
                q_optim.zero_grad()
                q_loss.backward()
                q_optim.step()

                # 3) Policy update (advantage-weighted regression)
                with torch.no_grad():
                    adv = q_target_a - v.detach()
                    weight = torch.exp(adv / self.temperature).clamp(max=100.0)
                pi_logit = self.policy.network.net(x).squeeze(-1)
                pi_loss = (
                    weight
                    * F.binary_cross_entropy_with_logits(pi_logit, a.float(), reduction="none")
                ).mean()
                pi_optim.zero_grad()
                pi_loss.backward()
                pi_optim.step()

                epoch_loss += float((v_loss + q_loss + pi_loss).item())
                n_batches += 1
            result.losses.append(epoch_loss / max(n_batches, 1))
            if (epoch + 1) % self.target_update == 0:
                self.q_target.load_state_dict(self.q_net.state_dict())
        self.policy.network.eval()
        return result
