"""
Conservative Q-Learning trainer (decision §3 — default for v1).

This is a simplified per-feature CQL adapted to the binary mutation
action space {no-flip, flip}. For each feature row we maintain a
2-output Q-head over the per-feature input channels (matching the
policy's feature view), train a TD loss against the immediate reward
plus a discounted bootstrap, and add the standard CQL regulariser:

    L_CQL = α * (logsumexp_a Q(s, a) - E_data[Q(s, a)])

which pushes the in-distribution action's Q up and out-of-distribution
actions' Q down. After training the policy network's per-feature logit
is set so that ``sigmoid(logit) = softmax(Q)[..., flip]`` — i.e. the
policy follows the learned Q's preference.
"""

from __future__ import annotations

from copy import deepcopy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from py_recipes.rl.policies.mlp import MLPPolicy, _PerFeatureMLP
from py_recipes.rl.replay_buffer import ReplayBuffer
from py_recipes.rl.trainers.base import TrainResult, _QHead, buffer_to_tensors


class CQLTrainer:
    """Per-feature Conservative Q-Learning."""

    name = "cql"

    def __init__(
        self,
        policy: MLPPolicy,
        lr: float = 1e-3,
        batch_size: int = 64,
        gamma: float = 0.95,
        cql_alpha: float = 1.0,
        target_update: int = 5,
    ):
        if not isinstance(policy, MLPPolicy):
            raise TypeError("CQLTrainer requires an MLPPolicy")
        self.policy = policy
        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.cql_alpha = float(cql_alpha)
        self.target_update = int(target_update)
        self.q_net = _QHead(hidden_dims=policy.hidden_dims).to(policy.device)
        self.q_target = deepcopy(self.q_net).to(policy.device)
        for p in self.q_target.parameters():
            p.requires_grad = False

    def fit(self, buffer: ReplayBuffer, epochs: int = 10) -> TrainResult:
        if epochs <= 0:
            raise ValueError(f"epochs must be positive, got {epochs}")
        if len(buffer) == 0:
            raise ValueError("cannot train on empty replay buffer")

        device = self.policy.device
        inputs, flips, rewards = buffer_to_tensors(buffer, device)
        # Action index: 1 = flip, 0 = no-flip.
        actions = flips.long()

        dataset = TensorDataset(inputs, actions, rewards)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        optim = torch.optim.Adam(self.q_net.parameters(), lr=self.lr)
        result = TrainResult()
        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0
            for x, a, r in loader:
                q_all = self.q_net(x)  # (B, 2)
                q_a = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
                with torch.no_grad():
                    next_q = self.q_target(x).max(dim=1).values
                td_target = r + self.gamma * next_q
                td_loss = F.smooth_l1_loss(q_a, td_target)
                # CQL regulariser: lower OOD Q, raise data-action Q.
                cql_loss = torch.logsumexp(q_all, dim=1).mean() - q_a.mean()
                loss = td_loss + self.cql_alpha * cql_loss
                optim.zero_grad()
                loss.backward()
                optim.step()
                epoch_loss += float(loss.item())
                n_batches += 1
            result.losses.append(epoch_loss / max(n_batches, 1))
            if (epoch + 1) % self.target_update == 0:
                self.q_target.load_state_dict(self.q_net.state_dict())

        # Distil Q-preferences into the policy network: align the policy's
        # per-feature logit with logit(softmax(Q)[..., flip]).
        self._distil_into_policy(inputs)
        return result

    @torch.no_grad()
    def _distil_into_policy(self, inputs: torch.Tensor) -> None:
        # 1 epoch of supervised regression of policy.logit -> Q-derived target.
        # Done in-place via SGD over the policy network.
        self.q_net.eval()
        self.policy.network.train()
        target_logits = self._q_to_policy_target(inputs).detach()
        optim = torch.optim.Adam(self.policy.network.parameters(), lr=self.lr)
        for _ in range(5):
            with torch.enable_grad():
                logits = self.policy.network.net(inputs).squeeze(-1)
                loss = F.mse_loss(logits, target_logits)
                optim.zero_grad()
                loss.backward()
                optim.step()
        self.policy.network.eval()

    @torch.no_grad()
    def _q_to_policy_target(self, inputs: torch.Tensor) -> torch.Tensor:
        q = self.q_net(inputs)  # (B, 2)
        flip_prob = F.softmax(q, dim=1)[:, 1].clamp(1e-6, 1 - 1e-6)
        return torch.log(flip_prob / (1 - flip_prob))
