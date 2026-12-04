"""
py_stacks: Model ensembling via stacking/meta-learning

Provides tools for combining multiple models using elastic net regularization.
"""

from .stacks import stacks, Stacks, BlendedStack, SimpleEnsemble, NestedEnsemble

__all__ = [
    "stacks",
    "Stacks",
    "BlendedStack",
    "SimpleEnsemble",
    "NestedEnsemble",
]

__version__ = "1.1.0"
