"""
Backward-compatible shim for py_tune.tune_grid.

All tuning functionality lives in py_tune.tune. This module re-exports
commonly used names so that ``from py_tune.tune_grid import TuneResults``
continues to work.
"""

from py_tune.tune import (
    tune_grid,
    grid_regular,
    TuneResults,
)

__all__ = [
    "tune_grid",
    "grid_regular",
    "TuneResults",
]
