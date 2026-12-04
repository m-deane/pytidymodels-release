"""
Immutable-collection helpers (Layer 0).

Canonical home for the frozen-mapping utilities used to make Blueprint and
ModelSpec truly immutable while remaining picklable:

- ``_deep_freeze_dict`` / ``_deep_freeze_value`` — recursively wrap dicts in
  ``MappingProxyType`` (and optionally convert lists to tuples).
- ``_unfreeze`` — recursively unwrap ``MappingProxyType`` so ``__getstate__``
  can produce a picklable plain-collection state.

This module is Layer 0: it imports nothing from any other ``py_*`` package and
is imported by ``py_hardhat`` (Layer 1), which re-exports these helpers for
back-compat with existing call sites.
"""

from collections.abc import Mapping
from types import MappingProxyType


def _is_array_like_sequence(v) -> bool:
    """True for ordered-collection types that are neither a literal
    dict/list/tuple nor a ``Mapping`` but still need the same tuple-freeze
    treatment: ``np.ndarray``, ``pd.Index``, ``pd.Series``, and similar
    array-likes. Detected via duck-typing (``.tolist()`` + ``__iter__``) so
    this Layer-0 module doesn't need a hard numpy/pandas import.

    Deliberately excludes:
    - ``str``/``bytes``/``bytearray``: scalar-like; must not be exploded
      into a tuple of characters.
    - anything already handled by the ``Mapping`` branch.
    - numpy/pandas *scalars* (``np.float64``, ``np.int64``, ...): these also
      expose ``.tolist()`` (returning a plain Python scalar) but have no
      ``__iter__``, so treating them as a sequence would crash.
    - 0-d arrays: ``hasattr(arr, '__iter__')`` is True for these but actually
      iterating raises ``TypeError: iteration over a 0-d array``.
    """
    if isinstance(v, (str, bytes, bytearray)):
        return False
    if isinstance(v, Mapping):
        return False
    if not hasattr(v, "tolist") or not hasattr(v, "__iter__"):
        return False
    if getattr(v, "ndim", 1) == 0:
        return False
    return True


def _unfreeze(val):
    """Recursively unwrap unpicklable MappingProxyType wrappers, PRESERVING
    sequence type.

    Used by ``__getstate__`` to produce a picklable state dict: the only thing
    that must be removed is ``MappingProxyType`` (which pickle cannot serialize).
    Sequence TYPE is preserved — lists stay lists, tuples stay tuples — and we
    only recurse to thaw any ``MappingProxyType`` nested inside them.

    History: this previously converted ``tuple → list``, which silently broke
    pickle round-trips for tuple-typed fields whose owning dataclass does not
    re-tuple them in ``__post_init__`` (e.g. ``TSBlueprint.order`` came back as
    ``[1, 1, 1]`` instead of ``(1, 1, 1)``). Preserving type avoids that whole
    class of bug while still removing the unpicklable wrappers.
    """
    if isinstance(val, MappingProxyType):
        return {k: _unfreeze(v) for k, v in val.items()}
    if isinstance(val, list):
        # ModelSpec.args keeps list-typed values (lists_to_tuples=False), which
        # can contain frozen dicts (e.g. monotone_constraints=[{...}]). Recurse
        # so nested mappingproxy objects are thawed — otherwise pickling the
        # __getstate__ result raises "cannot pickle 'mappingproxy' object".
        return [_unfreeze(v) for v in val]
    if isinstance(val, tuple):
        # Preserve tuple type (do NOT convert to list); recurse only to thaw any
        # nested MappingProxyType. Tuples are already picklable.
        return tuple(_unfreeze(v) for v in val)
    return val


def _deep_freeze_value(v, lists_to_tuples: bool = True):
    """Deep-freeze a single value.

    - dict / Mapping           → MappingProxyType (recursively frozen)
    - list / tuple / array-like → if ``lists_to_tuples`` (default), become a tuple
      (np.ndarray, pd.Index,      with each element recursively frozen; otherwise
      pd.Series, ...)             the original list/tuple TYPE is preserved (an
                                   array-like normalizes to a plain list first via
                                   ``.tolist()``) while each element is still
                                   recursively frozen (so a dict nested inside a
                                   list element is frozen but the sequence stays a
                                   list — needed where the public API documents a
                                   list value, e.g. ``ModelSpec.args['quantiles']``)
    - everything else          → returned unchanged

    Only literal ``dict``/``list``/``tuple`` used to be recognized here, so any
    other legitimate way of supplying these fields — ``pd.Index`` (what
    ``df.columns`` actually is), ``np.ndarray`` (what ``.values``/``.unique()``
    return), ``pd.Series``, or any other ``Mapping`` — silently bypassed the
    freeze and left a mutable object inside an ostensibly-frozen structure.
    Both branches below now dispatch on the general shape (any ``Mapping``; any
    ``list``/``tuple``/array-like sequence) rather than the exact concrete type.
    """
    if isinstance(v, Mapping):
        return _deep_freeze_dict(v, lists_to_tuples=lists_to_tuples)
    if isinstance(v, (list, tuple)) or _is_array_like_sequence(v):
        source = v.tolist() if hasattr(v, "tolist") else v
        frozen_items = (_deep_freeze_value(item, lists_to_tuples) for item in source)
        if lists_to_tuples or isinstance(v, tuple):
            return tuple(frozen_items)
        return [*frozen_items]
    return v


def _deep_freeze_dict(d, lists_to_tuples: bool = True) -> MappingProxyType:
    """Recursively freeze a mapping (truly deep).

    Nested dicts become MappingProxyType — including dicts reached *through* a
    list/tuple element — so callers cannot mutate a dict reached via a list
    element (e.g. ``args['monotone_constraints'][0]['x'] = ...``).

    ``d`` accepts any ``Mapping`` — a plain ``dict``, an already-frozen
    ``MappingProxyType``, or any other mapping type — not just a literal
    ``dict``, so re-freezing an already-frozen value (idempotent) or freezing
    a non-dict mapping both work instead of being silently skipped.

    ``lists_to_tuples`` controls sequence handling:
      - ``True`` (default, used by Blueprint): lists (and array-likes such as
        np.ndarray/pd.Index/pd.Series) become tuples (Blueprint's documented
        immutable contract).
      - ``False`` (used by ModelSpec.args): list values keep their list type so
        the public spec API stays list-typed (e.g. ``quantiles=[...]``), while
        dicts nested anywhere inside are still frozen.
    """
    return MappingProxyType({k: _deep_freeze_value(v, lists_to_tuples) for k, v in d.items()})


def _hashable(value):
    """Recursively convert a (possibly frozen) collection into a hashable value.

    ``MappingProxyType``/``dict`` is itself unhashable even when every key and
    value it holds is hashable (it defers to the wrapped dict, which never
    hashes) — so a frozen dataclass that stores one of these as a field gets an
    auto-generated ``__hash__`` from ``@dataclass(frozen=True)`` that exists but
    unconditionally raises ``TypeError`` at call time. Converting mappings to a
    key-sorted tuple of ``(key, _hashable(value))`` pairs (order-independent, so
    it agrees with dict equality) — and lists/tuples to a tuple of recursively
    hashed items — lets a manually-written ``__hash__`` actually work instead of
    just existing as a claim.
    """
    if isinstance(value, (MappingProxyType, dict)):
        return tuple(sorted((k, _hashable(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_hashable(v) for v in value)
    return value
