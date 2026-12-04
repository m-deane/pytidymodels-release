"""
RL components for the GA+RL hybrid feature-selection step.

Public surface:

- ``RLMutationPolicy`` — protocol every policy must satisfy.
- ``MLPPolicy`` — torch-backed reference implementation. Optional dep.
- ``ReplayBuffer`` / ``Transition`` — buffer used during GA exploration.
- ``FeatureImportanceCache`` — per-generation permutation/SHAP importance.
- ``make_offline_trainer`` — factory returning a ``cql`` / ``iql`` / ``bc`` trainer.

Companion plan: ``.claude_plans/rl_hybrid_implementation_plan.md``.
"""

from py_recipes.rl.action_mask import compute_action_mask, safe_to_flip
from py_recipes.rl.policies.base import RLMutationPolicy, RandomFlipPolicy
from py_recipes.rl.replay_buffer import ReplayBuffer, Transition
from py_recipes.rl.importance import FeatureImportanceCache
from py_recipes.rl.trainers.factory import make_offline_trainer

__all__ = [
    "RLMutationPolicy",
    "RandomFlipPolicy",
    "ReplayBuffer",
    "Transition",
    "FeatureImportanceCache",
    "compute_action_mask",
    "safe_to_flip",
    "make_offline_trainer",
]


def _try_import_mlp_policy():
    try:
        from py_recipes.rl.policies.mlp import MLPPolicy  # noqa: F401

        return MLPPolicy
    except ImportError:
        return None


MLPPolicy = _try_import_mlp_policy()
if MLPPolicy is not None:
    __all__.append("MLPPolicy")
