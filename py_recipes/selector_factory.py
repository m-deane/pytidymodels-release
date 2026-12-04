"""
Selector factory and dataset-variant helpers for py-recipes.

This module provides two small, composable utilities:

``make_selector(mode, ...)``
    A factory that builds a tidyselect-style column selector callable. The
    returned callable accepts a ``pd.DataFrame`` and returns a list of matching
    column names — the same contract every built-in selector in
    :mod:`py_recipes.selectors` follows, so the result can be passed straight to
    any ``step_*`` ``columns=`` argument.

``DatasetVariant(name, selector, stack, split)``
    A lightweight, frozen description of one "variant" of a dataset — a named
    column selection plus optional metadata (a preprocessing stack and a
    split label). Variants are handy when sweeping the same model/recipe over
    several feature subsets (e.g. "price_only", "macro", "all") and need a
    stable, hashable handle for each subset.

Both are intentionally dependency-free (pandas + stdlib only) so they can be
imported anywhere in the stack without pulling in heavy modeling deps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Union

import pandas as pd

from py_recipes.selectors import _picklable_selector

__all__ = ["make_selector", "make_pattern_selector", "DatasetVariant"]


# ---------------------------------------------------------------------------
# make_selector factory
# ---------------------------------------------------------------------------

# Valid modes:
#   - "include"             : keep exactly the named columns (order = data order)
#   - "exclude"             : keep every column EXCEPT the named ones
#   - "include_contains"    : keep columns whose name contains ANY pattern substring
#   - "exclude_contains"    : keep columns whose name contains NONE of the patterns
#   - "include_starts_with" : keep columns whose name starts with ANY pattern
#   - "exclude_starts_with" : keep columns whose name starts with NONE of the patterns
#   - "include_ends_with"   : keep columns whose name ends with ANY pattern
#   - "exclude_ends_with"   : keep columns whose name ends with NONE of the patterns
_CONTAINS_MODES = frozenset(
    {
        "include_contains",
        "exclude_contains",
        "include_starts_with",
        "exclude_starts_with",
        "include_ends_with",
        "exclude_ends_with",
    }
)
_VALID_MODES = frozenset({"include", "exclude"}) | _CONTAINS_MODES


def _as_str_list(value: Union[str, Sequence[str], None]) -> List[str]:
    """Normalize a str / sequence-of-str / None argument to a list of strings."""
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    return [str(v) for v in value]


@_picklable_selector
def make_selector(
    mode: str,
    columns: Union[str, Sequence[str], None] = None,
    *,
    patterns: Union[str, Sequence[str], None] = None,
    ignore_case: bool = False,
) -> Callable[[pd.DataFrame], List[str]]:
    """
    Build a column-selector callable.

    Parameters
    ----------
    mode : str
        One of:

        - ``"include"`` — select exactly the columns named in ``columns``
          (preserving the DataFrame's column order; missing names are skipped).
        - ``"exclude"`` — select every column EXCEPT those named in ``columns``.
        - ``"include_contains"`` — select columns whose name contains ANY of the
          substrings in ``patterns`` (or ``columns`` if ``patterns`` is omitted).
        - ``"exclude_contains"`` — select columns whose name contains NONE of the
          substrings in ``patterns`` (or ``columns`` if ``patterns`` is omitted).
        - ``"include_starts_with"`` / ``"exclude_starts_with"`` — same as the
          ``*_contains`` pair but matching with ``str.startswith``.
        - ``"include_ends_with"`` / ``"exclude_ends_with"`` — same as the
          ``*_contains`` pair but matching with ``str.endswith``.
    columns : str or sequence of str, optional
        Column names (for include/exclude) or substring patterns (for the
        pattern modes when ``patterns`` is not given).
    patterns : str or sequence of str, optional
        Explicit substring patterns for the pattern modes. Takes precedence over
        ``columns`` when both are supplied.
    ignore_case : bool, default False
        Case-insensitive matching for the pattern modes.

    Returns
    -------
    Callable[[pd.DataFrame], List[str]]
        A selector with a ``.mode`` attribute, suitable for any ``step_*``
        ``columns=`` argument.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"price": [1], "price_lag1": [2], "macro_cpi": [3]})
    >>> make_selector("include", ["price", "macro_cpi"])(df)
    ['price', 'macro_cpi']
    >>> make_selector("exclude", "macro_cpi")(df)
    ['price', 'price_lag1']
    >>> make_selector("include_contains", patterns="price")(df)
    ['price', 'price_lag1']
    >>> make_selector("exclude_contains", patterns="price")(df)
    ['macro_cpi']
    """
    if mode not in _VALID_MODES:
        raise ValueError(f"make_selector: mode must be one of {sorted(_VALID_MODES)}, got {mode!r}")

    names = _as_str_list(columns)
    pats = _as_str_list(patterns) if patterns is not None else names

    if mode in ("include", "exclude") and not names:
        raise ValueError(f"make_selector: mode={mode!r} requires a non-empty 'columns' argument.")
    if mode in _CONTAINS_MODES and not pats:
        raise ValueError(
            f"make_selector: mode={mode!r} requires non-empty 'patterns' "
            "(or 'columns') substrings."
        )

    if ignore_case:
        match_pats = [p.lower() for p in pats]
    else:
        match_pats = list(pats)

    # Which str method to match each pattern with, per mode family.
    if "starts_with" in mode:
        _match_one = lambda target, p: target.startswith(p)  # noqa: E731
    elif "ends_with" in mode:
        _match_one = lambda target, p: target.endswith(p)  # noqa: E731
    else:  # contains family
        _match_one = lambda target, p: p in target  # noqa: E731

    def selector(data: pd.DataFrame) -> List[str]:
        cols = list(data.columns)
        if mode == "include":
            wanted = set(names)
            return [c for c in cols if c in wanted]
        if mode == "exclude":
            unwanted = set(names)
            return [c for c in cols if c not in unwanted]

        # pattern modes (contains / starts_with / ends_with)
        def _matches_any(col: str) -> bool:
            target = col.lower() if ignore_case else col
            return any(_match_one(target, p) for p in match_pats)

        if mode.startswith("include_"):
            return [c for c in cols if _matches_any(c)]
        # exclude_* family
        return [c for c in cols if not _matches_any(c)]

    selector.mode = mode  # type: ignore[attr-defined]
    return selector


# ---------------------------------------------------------------------------
# make_pattern_selector factory (multi-rule include/exclude combinator)
# ---------------------------------------------------------------------------


@_picklable_selector
def make_pattern_selector(
    *,
    include_contains: Union[str, Sequence[str], None] = None,
    include_starts_with: Union[str, Sequence[str], None] = None,
    include_ends_with: Union[str, Sequence[str], None] = None,
    exclude_contains: Union[str, Sequence[str], None] = None,
    exclude_starts_with: Union[str, Sequence[str], None] = None,
    exclude_ends_with: Union[str, Sequence[str], None] = None,
    include_combine: str = "any",
    ignore_case: bool = False,
) -> Callable[[pd.DataFrame], List[str]]:
    """
    Build a multi-rule pattern selector combining include/exclude rules.

    This is a richer cousin of :func:`make_selector` that combines several
    substring / prefix / suffix rules into a single column selector. It mirrors
    the dashboard ``"pattern_combo"`` column-config shape.

    Parameters
    ----------
    include_contains, include_starts_with, include_ends_with : str or seq of str, optional
        Include rules. A column matches a rule if its name *contains* /
        *starts with* / *ends with* (respectively) any of the rule's patterns.
    exclude_contains, exclude_starts_with, exclude_ends_with : str or seq of str, optional
        Exclude rules. They ALWAYS subtract from the included set.
    include_combine : {"any", "all"}, default "any"
        How to combine the *include* rules when more than one is given:

        - ``"any"`` (default) — UNION of the per-rule matched sets.
        - ``"all"`` — INTERSECTION of the per-rule matched sets.

        Ignored when no include rules are supplied.
    ignore_case : bool, default False
        Case-insensitive matching applied to every include/exclude rule.

    Returns
    -------
    Callable[[pd.DataFrame], List[str]]
        A selector with ``.mode == "pattern_combo"``, returning matching column
        names in the DataFrame's original column order. Suitable for any
        ``step_*`` ``columns=`` argument.

    Notes
    -----
    Semantics (per the Feature-2 contract):

    - Each INDIVIDUAL pattern is a rule resolving to the columns it matches
      (contains=substring, starts_with=``str.startswith``,
      ends_with=``str.endswith``). So ``include_contains=["margin", "lag"]`` is
      TWO include rules, not one.
    - If ANY include rules are given, ``combined`` is the UNION of their sets
      (``include_combine="any"``) or the INTERSECTION (``include_combine="all"`` —
      a column must match EVERY pattern, e.g. contains "margin" AND "lag").
    - If NO include rules are given, ``combined`` is ALL columns.
    - Exclude rules ALWAYS subtract: any column matching ANY exclude rule (union
      of excludes) is removed from ``combined``.
    - Original DataFrame column order is preserved; ``ignore_case`` applies to
      every match.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame(
    ...     {"margin": [1], "price_lag1": [2], "sin_x": [3], "vol_roll": [4]}
    ... )
    >>> sel = make_pattern_selector(
    ...     include_contains=["margin", "lag"],
    ...     exclude_contains="sin",
    ...     exclude_ends_with="roll",
    ... )
    >>> sel(df)
    ['margin', 'price_lag1']
    """
    if include_combine not in ("any", "all"):
        raise ValueError(
            "make_pattern_selector: include_combine must be 'any' or 'all', "
            f"got {include_combine!r}"
        )

    def _norm(value: Union[str, Sequence[str], None]) -> List[str]:
        pats = _as_str_list(value)
        return [p.lower() for p in pats] if ignore_case else pats

    # (match_fn, patterns) tuples for each non-empty rule.
    def _contains(target: str, pats: List[str]) -> bool:
        return any(p in target for p in pats)

    def _starts(target: str, pats: List[str]) -> bool:
        return any(target.startswith(p) for p in pats)

    def _ends(target: str, pats: List[str]) -> bool:
        return any(target.endswith(p) for p in pats)

    # Each INDIVIDUAL pattern is its own rule, so include_combine="all" means a
    # column must match EVERY pattern (e.g. contains "margin" AND contains "lag"),
    # not merely every matcher family. include_combine="any" unions all matches.
    include_rules = []
    for value, fn in (
        (include_contains, _contains),
        (include_starts_with, _starts),
        (include_ends_with, _ends),
    ):
        for p in _norm(value):
            include_rules.append((fn, [p]))

    # Excludes always union-subtract, so per-pattern vs per-family is equivalent;
    # kept per-pattern for consistency.
    exclude_rules = []
    for value, fn in (
        (exclude_contains, _contains),
        (exclude_starts_with, _starts),
        (exclude_ends_with, _ends),
    ):
        for p in _norm(value):
            exclude_rules.append((fn, [p]))

    def selector(data: pd.DataFrame) -> List[str]:
        cols = list(data.columns)

        def _target(col: str) -> str:
            return col.lower() if ignore_case else col

        # Build the included set.
        if include_rules:
            per_rule_sets = []
            for fn, pats in include_rules:
                per_rule_sets.append({c for c in cols if fn(_target(c), pats)})
            if include_combine == "all":
                combined = set(per_rule_sets[0])
                for s in per_rule_sets[1:]:
                    combined &= s
            else:  # "any"
                combined = set()
                for s in per_rule_sets:
                    combined |= s
        else:
            combined = set(cols)

        # Subtract excludes (union of all exclude rules).
        if exclude_rules:
            for fn, pats in exclude_rules:
                combined -= {c for c in cols if fn(_target(c), pats)}

        # Preserve original column order.
        return [c for c in cols if c in combined]

    selector.mode = "pattern_combo"  # type: ignore[attr-defined]
    return selector


# ---------------------------------------------------------------------------
# DatasetVariant helper
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetVariant:
    """
    A named description of one variant (feature subset) of a dataset.

    A ``DatasetVariant`` bundles a column ``selector`` with light metadata so
    the same model/recipe can be swept over several feature subsets, each
    addressed by a stable name.

    Parameters
    ----------
    name : str
        Stable identifier for the variant (e.g. ``"price_only"``, ``"macro"``).
    selector : callable, optional
        A selector callable (typically from :func:`make_selector` or the
        built-in :mod:`py_recipes.selectors`) returning the variant's columns
        for a given DataFrame. When ``None``, :meth:`columns` returns all
        columns.
    stack : str, optional
        Free-form label for the preprocessing/feature stack this variant uses
        (e.g. ``"lags+rolling"``). Purely descriptive metadata.
    split : str, optional
        Free-form label for the data split this variant applies to
        (e.g. ``"train"``, ``"holdout"``). Purely descriptive metadata.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"price": [1], "price_lag1": [2], "macro_cpi": [3]})
    >>> v = DatasetVariant("price", make_selector("include_contains", patterns="price"))
    >>> v.columns(df)
    ['price', 'price_lag1']
    """

    name: str
    selector: Optional[Callable[[pd.DataFrame], List[str]]] = None
    stack: Optional[str] = None
    split: Optional[str] = None

    def columns(self, data: pd.DataFrame) -> List[str]:
        """Resolve this variant's columns against ``data``."""
        if self.selector is None:
            return list(data.columns)
        return list(self.selector(data))

    def apply(self, data: pd.DataFrame) -> pd.DataFrame:
        """Return ``data`` subset to this variant's columns (selector order)."""
        cols = self.columns(data)
        present = [c for c in cols if c in data.columns]
        return data[present].copy()
