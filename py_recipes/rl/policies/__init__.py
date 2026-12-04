"""Policy implementations for RL-guided GA mutation."""

from py_recipes.rl.policies.base import RLMutationPolicy, RandomFlipPolicy

__all__ = ["RLMutationPolicy", "RandomFlipPolicy"]

try:
    from py_recipes.rl.policies.mlp import MLPPolicy  # noqa: F401

    __all__.append("MLPPolicy")
except ImportError:
    MLPPolicy = None
