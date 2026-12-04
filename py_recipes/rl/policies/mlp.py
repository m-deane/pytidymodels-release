"""
Torch-backed MLP mutation policy (decision §1: PyTorch is the v1 backend).

The network is a per-feature MLP with shared weights: for each feature
index ``i`` we feed a small vector of local + global state (the bit
itself, its constraint penalty, its cached importance, the global
generation progress and population diversity) and read out a flip
logit. Sharing weights across features makes the policy n_features-
agnostic, so a single trained policy can be applied to problems of
different widths.

Sampling is deferred to numpy via the GA's ``rng`` so the GA's
single-seed reproducibility contract is preserved (decision §2).
"""

from __future__ import annotations

from typing import Any, Dict, Mapping

import numpy as np

try:
    import torch
    import torch.nn as nn
except ImportError as exc:  # pragma: no cover - import guard
    raise ImportError(
        "MLPPolicy requires PyTorch. Install with `pip install py-tidymodels[rl]` "
        "or `pip install torch` directly."
    ) from exc


# Per-feature input channels (kept in sync with FEATURE_NAMES).
FEATURE_NAMES = (
    "bit",  # current chromosome bit (0/1)
    "penalty",  # per-feature constraint penalty (≥0)
    "importance",  # cached feature importance (any sign)
    "generation_progress",  # broadcast scalar in [0, 1]
    "diversity_index",  # broadcast scalar in [0, 1]
    "mutation_rate",  # broadcast scalar in [0, 1]
)
N_INPUT_CHANNELS = len(FEATURE_NAMES)


class _PerFeatureMLP(nn.Module):
    """Shared-weights MLP applied independently to each feature row."""

    def __init__(self, hidden_dims=(32, 16), n_input_channels: int = N_INPUT_CHANNELS):
        super().__init__()
        layers = []
        prev = n_input_channels
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: "torch.Tensor") -> "torch.Tensor":
        # x: (batch, n_features, n_input_channels) -> (batch, n_features)
        # Apply MLP pointwise; reshape to (-1, C), forward, reshape back.
        b, n, c = x.shape
        flat = x.reshape(b * n, c)
        out = self.net(flat).reshape(b, n)
        return out


class MLPPolicy:
    """
    Torch MLP policy that emits per-feature flip logits.

    Parameters
    ----------
    n_features
        Width of the chromosome. Stored for sanity checks; the network
        itself is per-feature so it generalises across widths.
    hidden_dims
        Hidden-layer sizes for the per-feature MLP.
    seed
        Seed for the policy's torch generator. Independent of the GA
        seed; the GA's ``rng`` is used for action sampling so policy
        outputs remain deterministic given (state, GA seed).
    device
        Torch device string; defaults to ``"cpu"`` since RL training
        in v1 is small-scale.

    Notes
    -----
    Pickle support: ``__getstate__``/``__setstate__`` use
    ``state_dict()`` so weights survive minor torch upgrades
    (decision §2 in the implementation plan).
    """

    api_version: int = 1

    def __init__(
        self,
        n_features: int,
        hidden_dims=(32, 16),
        seed: int = 42,
        device: str = "cpu",
    ):
        if n_features <= 0:
            raise ValueError(f"n_features must be positive, got {n_features}")
        self.n_features = int(n_features)
        self.hidden_dims = tuple(hidden_dims)
        self.seed = int(seed)
        self.device = torch.device(device)

        torch.manual_seed(self.seed)
        self.network = _PerFeatureMLP(hidden_dims=self.hidden_dims).to(self.device)
        self.network.eval()

    # --- Inference ------------------------------------------------------

    def _build_input(self, chromosome: np.ndarray, context: Mapping[str, Any]) -> "torch.Tensor":
        n = int(context["n_features"])
        if n != chromosome.shape[0]:
            raise ValueError(f"chromosome width {chromosome.shape[0]} != context n_features {n}")

        penalty = context.get("per_feature_penalties")
        importance = context.get("feature_importance")
        gen_prog = float(context.get("generation_progress", 0.0))
        diversity = float(context.get("diversity_index", 0.5))
        mut_rate = float(context.get("mutation_rate", 0.0))

        if penalty is None:
            penalty = np.zeros(n, dtype=np.float32)
        else:
            penalty = np.asarray(penalty, dtype=np.float32).reshape(n)
        if importance is None:
            importance = np.zeros(n, dtype=np.float32)
        else:
            importance = np.asarray(importance, dtype=np.float32).reshape(n)

        rows = np.stack(
            [
                chromosome.astype(np.float32),
                penalty,
                importance,
                np.full(n, gen_prog, dtype=np.float32),
                np.full(n, diversity, dtype=np.float32),
                np.full(n, mut_rate, dtype=np.float32),
            ],
            axis=1,
        )  # (n_features, n_input_channels)
        return torch.from_numpy(rows).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def flip_probs(self, chromosome: np.ndarray, context: Mapping[str, Any]) -> np.ndarray:
        """Return per-feature flip probability (sigmoid of logits)."""
        x = self._build_input(chromosome, context)
        logits = self.network(x).squeeze(0).cpu().numpy()
        # Numerically stable sigmoid:
        return 1.0 / (1.0 + np.exp(-logits))

    def predict_mutation(
        self,
        chromosome: np.ndarray,
        context: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        probs = self.flip_probs(chromosome, context)

        # Mask mandatory/forbidden BEFORE sampling so they never flip.
        mandatory = list(context.get("mandatory_indices", []))
        forbidden = list(context.get("forbidden_indices", []))
        if mandatory:
            probs[mandatory] = 0.0
        if forbidden:
            probs[forbidden] = 0.0

        # Sample bernoulli flips with the GA's rng (decision §2).
        flips = rng.random(self.n_features) < probs
        mutated = chromosome.copy()
        mutated[flips] = 1 - mutated[flips]

        # Re-enforce hard invariants in case anything slipped through.
        if mandatory:
            mutated[mandatory] = 1
        if forbidden:
            mutated[forbidden] = 0
        return mutated.astype(np.uint8, copy=False)

    # --- Pickle support -------------------------------------------------

    def state_dict_safe(self) -> Dict[str, Any]:
        """Pickle-friendly representation of the policy (weights + config)."""
        return {
            "n_features": self.n_features,
            "hidden_dims": self.hidden_dims,
            "seed": self.seed,
            "device": str(self.device),
            "weights": {k: v.cpu().clone() for k, v in self.network.state_dict().items()},
            "api_version": self.api_version,
        }

    def load_state_dict_safe(self, state: Dict[str, Any]) -> None:
        if state.get("api_version") != self.api_version:
            raise ValueError(
                f"Policy api_version mismatch: {state.get('api_version')} vs {self.api_version}"
            )
        self.network.load_state_dict(state["weights"])

    def __getstate__(self) -> Dict[str, Any]:
        return self.state_dict_safe()

    def __setstate__(self, state: Dict[str, Any]) -> None:
        self.__init__(
            n_features=state["n_features"],
            hidden_dims=state["hidden_dims"],
            seed=state["seed"],
            device=state["device"],
        )
        self.load_state_dict_safe(state)
