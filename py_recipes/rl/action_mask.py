"""
Structural action mask for the RL mutation policy.

The mask says which chromosome bits a policy is *allowed* to flip given
the GA's hard structural constraints (mandatory / forbidden / max_features).
It deliberately knows nothing about statistical penalties (those live in
:class:`py_recipes.utils.constraints.ConstraintEvaluator`); structural
constraints are enforced separately because they are deterministic and
must hold for every chromosome.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np


def compute_action_mask(
    chromosome: np.ndarray,
    *,
    mandatory_indices: Optional[Iterable[int]] = None,
    forbidden_indices: Optional[Iterable[int]] = None,
    max_features: Optional[int] = None,
) -> np.ndarray:
    """
    Return a boolean mask indicating which bits of ``chromosome`` may be
    flipped without violating the GA's structural constraints.

    Parameters
    ----------
    chromosome
        Binary uint8 vector of shape ``(n_features,)``.
    mandatory_indices
        Indices that must remain ``1``. Cannot be flipped.
    forbidden_indices
        Indices that must remain ``0``. Cannot be flipped.
    max_features
        Maximum number of selected features. If selecting one more
        would exceed this budget, that feature's flip-up is masked out.
        Flips from ``1`` to ``0`` are always allowed under this rule
        (they reduce the count).

    Returns
    -------
    np.ndarray
        Boolean mask of shape ``(n_features,)``. ``True`` = flip
        permitted; ``False`` = bit is locked.

    Raises
    ------
    ValueError
        If ``mandatory_indices`` and ``forbidden_indices`` overlap, or
        if any index is out of bounds for ``chromosome``, or if
        ``max_features`` is non-positive.
    """
    chrom = np.asarray(chromosome).reshape(-1)
    n = chrom.shape[0]
    mand = set(int(i) for i in (mandatory_indices or []))
    forb = set(int(i) for i in (forbidden_indices or []))

    overlap = mand & forb
    if overlap:
        raise ValueError(f"mandatory_indices and forbidden_indices overlap at {sorted(overlap)}")
    for idx in mand | forb:
        if idx < 0 or idx >= n:
            raise ValueError(f"index {idx} out of bounds for chromosome of length {n}")
    if max_features is not None:
        if max_features <= 0:
            raise ValueError(f"max_features must be positive, got {max_features}")
        if len(mand) > max_features:
            raise ValueError(
                f"mandatory_indices count ({len(mand)}) exceeds max_features "
                f"({max_features}); chromosome can never satisfy the budget"
            )

    mask = np.ones(n, dtype=bool)
    for idx in mand:
        mask[idx] = False
    for idx in forb:
        mask[idx] = False

    if max_features is not None and int(chrom.sum()) >= max_features:
        # At budget: flip-down (1 -> 0) is fine; flip-up (0 -> 1) is not.
        flip_up_blocked = chrom == 0
        mask &= ~flip_up_blocked
        # Mandatory and forbidden are already locked above; this re-mask
        # is harmless for them.
    return mask


def safe_to_flip(
    chromosome: np.ndarray,
    index: int,
    *,
    mandatory_indices: Optional[Iterable[int]] = None,
    forbidden_indices: Optional[Iterable[int]] = None,
    max_features: Optional[int] = None,
) -> bool:
    """Convenience: ``compute_action_mask(...)[index]``."""
    return bool(
        compute_action_mask(
            chromosome,
            mandatory_indices=mandatory_indices,
            forbidden_indices=forbidden_indices,
            max_features=max_features,
        )[int(index)]
    )
