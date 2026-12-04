"""
FoldContext and VintageContext — lightweight metadata containers for fold-aware
selection steps.

Usage
-----
Set ``prepared_recipe.fold_context = FoldContext(fold_index=2, n_folds=5)``
before calling ``prepared_recipe.bake(data)``.  The context is attached to
``data.attrs['_fold_context']`` inside the bake loop so that any prepared step
can inspect it without requiring a signature change to ``bake()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional


@dataclass
class FoldContext:
    """
    Metadata passed through ``PreparedRecipe.bake()`` to make selection steps
    fold-aware without changing ``bake()`` signatures.

    Set ``prepared_recipe.fold_context = FoldContext(...)`` before calling
    ``bake()``.  Steps read it from ``data.attrs['_fold_context']``.

    Attributes
    ----------
    fold_index : int
        0-based index of the current fold within the cross-validation scheme.
    n_folds : int
        Total number of folds in the CV.
    train_indices : array-like or None
        Row indices (positional or label-based) belonging to the training split
        for this fold.  ``None`` when not available.
    test_indices : array-like or None
        Row indices belonging to the test/validation split for this fold.
        ``None`` when not available.
    as_of_date : datetime-like or None
        Point-in-time date for vintage / expanding-window mode.  ``None`` in
        standard CV.
    extra : dict
        Arbitrary key-value metadata for extensibility.
    """

    fold_index: int = 0
    n_folds: int = 1
    train_indices: Optional[Any] = None
    test_indices: Optional[Any] = None
    as_of_date: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VintageContext:
    """
    Point-in-time metadata for vintage backtesting.

    Carries the as-of date so selection steps can optionally restrict their
    analysis to data available as of that date, avoiding look-ahead bias.

    Attributes
    ----------
    as_of_date : datetime-like
        The cut-off date for the vintage.  Required.
    vintage_index : int
        0-based index of this vintage within the backtest sequence.
    n_vintages : int
        Total number of vintages in the backtest.
    extra : dict
        Arbitrary key-value metadata for extensibility.
    """

    as_of_date: Any
    vintage_index: int = 0
    n_vintages: int = 1
    extra: Dict[str, Any] = field(default_factory=dict)
