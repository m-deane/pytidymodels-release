"""
Factory for offline RL trainers.

Use::

    trainer = make_offline_trainer("cql", policy=policy, cql_alpha=1.0)
    trainer.fit(replay_buffer, epochs=50)

Trainer modules are imported lazily inside :func:`make_offline_trainer`
so importing this module does not pull in torch. This protects no-torch
installs from a transitive ``ImportError`` if any future code adds a
top-level reference to the factory.
"""

from __future__ import annotations

from typing import Any

# Registry maps name -> (module path, class name) so we can defer the
# torch-bearing import until the user actually requests a trainer.
_REGISTRY = {
    "cql": ("py_recipes.rl.trainers.cql", "CQLTrainer"),
    "iql": ("py_recipes.rl.trainers.iql", "IQLTrainer"),
    "bc": ("py_recipes.rl.trainers.bc", "BCTrainer"),
}


def _resolve(name: str):
    module_path, cls_name = _REGISTRY[name]
    import importlib

    module = importlib.import_module(module_path)
    return getattr(module, cls_name)


def make_offline_trainer(name: str, *, policy: Any, **kwargs):
    """
    Construct a trainer by name.

    Parameters
    ----------
    name
        ``"cql"`` (default), ``"iql"``, or ``"bc"``.
    policy
        Policy instance the trainer will update in place.
    **kwargs
        Forwarded to the trainer constructor. Unknown CQL-only kwargs
        passed when name=="iql" (or vice versa) are filtered out so the
        same kwargs dict can be shared.
    """
    if name not in _REGISTRY:
        raise ValueError(f"unknown offline trainer {name!r}; choose from {sorted(_REGISTRY)}")
    cls = _resolve(name)

    # Filter kwargs to those accepted by the chosen trainer's __init__.
    import inspect

    accepted = set(inspect.signature(cls.__init__).parameters) - {"self", "policy"}
    filtered = {k: v for k, v in kwargs.items() if k in accepted}
    return cls(policy=policy, **filtered)
