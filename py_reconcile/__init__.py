"""
py_reconcile: Hierarchical time series reconciliation

Provides methods for ensuring coherence in hierarchical forecast structures,
where child series must sum to parent series at all levels.
"""

from .hierarchy import HierarchySpec
from .methods import BottomUp, TopDown, MinTrace, OptimalCombination
from .reconciler import reconcile
from .results import ReconciliationResults

__all__ = [
    "HierarchySpec",
    "BottomUp",
    "TopDown",
    "MinTrace",
    "OptimalCombination",
    "reconcile",
    "ReconciliationResults",
]

__version__ = "1.1.0"
