"""Shared product-type constants for core containers."""

from __future__ import annotations

VALID_PRODUCT_TYPES: frozenset[str] = frozenset({"outright", "spread", "margin"})
