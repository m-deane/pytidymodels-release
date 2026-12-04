"""Deprecated-parameter helpers for the Recipe step front door.

Kept free of pandas so signature-sensitive tests can exec
``_resolve_date_column_name`` from this file alone.
"""

import warnings
from typing import Any, Optional

# Sentinel for "argument not supplied" so a step method can tell an explicit
# ``None`` (a valid value) from an omitted deprecated-alias keyword.
_UNSET = object()


def _resolve_deprecated_alias(
    canonical_name: str,
    canonical_value: Any,
    alias_name: str,
    alias_value: Any,
    step_name: str,
):
    """Harmonize a canonical parameter with a deprecated alias (USE-02..05).

    Non-breaking deprecated-alias resolution shared by the time-series step
    methods. The canonical name remains the documented spelling; the alias is
    accepted for backwards/cross-step compatibility and emits a
    ``DeprecationWarning`` pointing users at the canonical name.

    Args:
        canonical_name: The preferred parameter name (e.g. ``"stats"``).
        canonical_value: The value passed to the canonical parameter, or
            ``_UNSET`` if the caller did not supply it.
        alias_name: The deprecated alias name (e.g. ``"statistics"``).
        alias_value: The value passed to the alias, or ``_UNSET`` if omitted.
        step_name: Step method name, used only in the warning/error message.

    Returns:
        The resolved value (canonical takes precedence when both are supplied).

    Raises:
        ValueError: If both names are supplied with *conflicting* non-None
            values (ambiguous request).
    """
    canonical_given = canonical_value is not _UNSET
    alias_given = alias_value is not _UNSET

    if alias_given:
        warnings.warn(
            f"{step_name}: parameter '{alias_name}' is deprecated; "
            f"use '{canonical_name}' instead.",
            DeprecationWarning,
            stacklevel=3,
        )

    if canonical_given and alias_given:
        if canonical_value != alias_value:
            raise ValueError(
                f"{step_name}: conflicting values for '{canonical_name}' "
                f"({canonical_value!r}) and deprecated alias '{alias_name}' "
                f"({alias_value!r}); supply only one."
            )
        return canonical_value
    if alias_given:
        return alias_value
    if canonical_given:
        return canonical_value
    return _UNSET


def _resolve_date_column_name(
    step_name: str,
    *,
    date_column: Optional[str] = None,
    date_col: Optional[str] = None,
    time_column: Optional[str] = None,
    default: str = "date",
) -> str:
    """Resolve ``date_column`` and its ``date_col`` / ``time_column`` aliases.

    ``step_ragged_edge`` accepts the canonical name plus two aliases. When
    more than one is passed they must name the same column; an alias without
    ``date_column`` warns and is still honored.
    """
    provided = {
        "date_column": date_column,
        "date_col": date_col,
        "time_column": time_column,
    }
    given = {name: value for name, value in provided.items() if value is not None}
    if not given:
        return default
    if len(set(given.values())) > 1:
        raise ValueError(f"{step_name}: conflicting date column names {given}")
    if "date_column" not in given:
        alias = next(iter(given))
        warnings.warn(
            f"{step_name}: parameter '{alias}' is an alias; use 'date_column'.",
            DeprecationWarning,
            stacklevel=3,
        )
    return next(iter(given.values()))
