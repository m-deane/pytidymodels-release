"""
Base protocol for RL mutation policies plus a no-torch reference policy.

The :class:`RLMutationPolicy` protocol is the contract every policy plugged
into ``GeneticAlgorithm.mutate(..., mutation_policy=...)`` must satisfy.

The :class:`RandomFlipPolicy` is a numpy-only reference implementation that
mimics the GA's default uniform bit-flip behaviour. It is used as a sanity
baseline in unit tests and as a fallback when torch is not installed.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class RLMutationPolicy(Protocol):
    """
    Protocol every RL mutation policy must implement.

    Implementations decide which bits of an input chromosome to flip.
    The GA wraps each call with constraint guards (mandatory=1,
    forbidden=0, max_features, at-least-one), so the policy is
    encouraged but not required to respect those invariants on its own.

    Attributes
    ----------
    api_version : int
        Bumped only on breaking changes to ``predict_mutation``. v1.
    """

    api_version: int

    def predict_mutation(
        self,
        chromosome: np.ndarray,
        context: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Return a mutated chromosome.

        Parameters
        ----------
        chromosome
            uint8 binary vector of shape ``(n_features,)``.
        context
            Per-call context dict. Required keys:

            - ``mandatory_indices`` : list[int]
            - ``forbidden_indices`` : list[int]
            - ``max_features`` : int | None
            - ``mutation_rate`` : float
            - ``generation`` : int
            - ``n_features`` : int

            Optional keys (set when available):

            - ``per_feature_penalties`` : np.ndarray, shape (n_features,)
            - ``feature_importance`` : np.ndarray, shape (n_features,)
            - ``diversity_index`` : float in [0, 1]
            - ``generation_progress`` : float in [0, 1]
        rng
            ``numpy.random.Generator`` for any stochastic ops. Using this
            generator (rather than torch's global RNG) keeps the GA's
            single-seed reproducibility contract intact.

        Returns
        -------
        np.ndarray
            uint8 binary vector of shape ``(n_features,)``.
        """
        ...


class RandomFlipPolicy:
    """
    Reference policy that reproduces vanilla uniform bit-flip mutation.

    Useful as a numpy-only baseline (no torch dep) and as a sanity
    benchmark in tests: a GA wired to ``RandomFlipPolicy`` should
    produce trajectories statistically indistinguishable from a GA
    using the default ``mutate``.
    """

    api_version: int = 1

    def predict_mutation(
        self,
        chromosome: np.ndarray,
        context: Mapping[str, Any],
        rng: np.random.Generator,
    ) -> np.ndarray:
        n_features = int(context["n_features"])
        mandatory = set(context.get("mandatory_indices", []))
        forbidden = set(context.get("forbidden_indices", []))
        rate = float(context["mutation_rate"])

        mutated = chromosome.copy()
        # Per-bit Bernoulli flip outside mandatory/forbidden indices.
        for i in range(n_features):
            if i in mandatory or i in forbidden:
                continue
            if rng.random() < rate:
                mutated[i] = 1 - mutated[i]
        return mutated.astype(np.uint8, copy=False)


def state_dict_safe(policy: Any) -> Dict[str, Any]:
    """
    Return a pickle-friendly dict for any policy.

    Falls back to ``{}`` for stateless policies. Torch policies
    override this via :meth:`MLPPolicy.state_dict_safe`.
    """
    fn = getattr(policy, "state_dict_safe", None)
    return fn() if callable(fn) else {}
