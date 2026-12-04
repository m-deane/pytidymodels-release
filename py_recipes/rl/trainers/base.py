"""Common trainer scaffolding shared by BC / CQL / IQL."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "Offline RL trainers require PyTorch. Install with " "`pip install py-tidymodels[rl]`."
    ) from exc

from py_recipes.rl.policies.mlp import MLPPolicy, _PerFeatureMLP, N_INPUT_CHANNELS
from py_recipes.rl.replay_buffer import ReplayBuffer


@dataclass
class TrainResult:
    """Per-epoch loss trace returned by trainers."""

    losses: List[float] = field(default_factory=list)

    @property
    def final_loss(self) -> float:
        return self.losses[-1] if self.losses else float("nan")

    @property
    def reduced(self) -> bool:
        """True iff final_loss < initial_loss (sanity gate)."""
        return len(self.losses) >= 2 and self.losses[-1] < self.losses[0]


def buffer_to_tensors(buffer: ReplayBuffer, device: "torch.device"):
    """
    Build a TensorDataset of per-feature input rows from a ReplayBuffer.

    Each transition contributes ``n_features`` rows (one per feature).
    Inputs match ``MLPPolicy._build_input``'s channel order.

    Returns
    -------
    inputs : (N * n_features, N_INPUT_CHANNELS) float32
    flips  : (N * n_features,) float32 — historical flip decisions
    rewards: (N * n_features,) float32 — broadcast per-feature reward
    """
    arrays = buffer.to_arrays()
    chrom = arrays["chromosome"].astype(np.float32)  # (N, F)
    flip = arrays["flip"].astype(np.float32)  # (N, F)
    pen = arrays["per_feature_penalty"].astype(np.float32)  # (N, F)
    imp = arrays["feature_importance"].astype(np.float32)  # (N, F)
    gen = arrays["generation_progress"].astype(np.float32)  # (N,)
    div = arrays["diversity_index"].astype(np.float32)  # (N,)
    mut = arrays["mutation_rate"].astype(np.float32)  # (N,)
    rew = arrays["reward"].astype(np.float32)  # (N,)

    n, f = chrom.shape
    gen_b = np.broadcast_to(gen[:, None], (n, f))
    div_b = np.broadcast_to(div[:, None], (n, f))
    mut_b = np.broadcast_to(mut[:, None], (n, f))
    rew_b = np.broadcast_to(rew[:, None], (n, f))

    rows = np.stack([chrom, pen, imp, gen_b, div_b, mut_b], axis=-1)  # (N, F, C)
    rows = rows.reshape(n * f, N_INPUT_CHANNELS)
    flip_flat = flip.reshape(n * f)
    rew_flat = rew_b.reshape(n * f)

    return (
        torch.from_numpy(rows).to(device),
        torch.from_numpy(flip_flat).to(device),
        torch.from_numpy(rew_flat).to(device),
    )


class _QHead(nn.Module):
    """Two-output MLP per feature: Q(s, no-flip) and Q(s, flip)."""

    def __init__(self, hidden_dims=(32, 16), n_input_channels: int = N_INPUT_CHANNELS):
        super().__init__()
        layers = []
        prev = n_input_channels
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 2))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        # x: (B, n_input_channels) -> (B, 2)
        return self.net(x)
