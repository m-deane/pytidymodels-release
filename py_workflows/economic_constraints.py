"""Expected coefficient signs.

One dict on the workflow is the source of truth. Boosting engines receive it
as ``monotone_constraints`` in post-recipe column order. Linear coefficients
are checked, not constrained.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

_INCREASING_SUFFIXES = ("_log", "_sqrt", "_boxcox", "_yeojohnson")
_DECREASING_SUFFIXES = ("_inverse",)
_VALID_SIGNS = (-1, 0, 1)


def validate_expected_signs(signs: Optional[Dict[str, int]]) -> Dict[str, int]:
    """Return a copy with signs restricted to -1, 0, and 1."""
    if not signs:
        return {}
    if not isinstance(signs, dict):
        raise TypeError(
            "expected signs must be a dict of variable name to -1, 0, or 1, "
            "got {0}".format(type(signs).__name__)
        )
    cleaned: Dict[str, int] = {}
    for name, sign in signs.items():
        if isinstance(sign, bool) or sign not in _VALID_SIGNS:
            raise ValueError(
                "expected sign for {0!r} must be -1, 0, or 1, got {1!r}".format(name, sign)
            )
        cleaned[str(name)] = int(sign)
    return cleaned


def _sign_for_column(column: str, signs: Dict[str, int]) -> Tuple[int, Optional[str]]:
    if column in signs:
        return signs[column], None
    if column == "Intercept":
        return 0, None
    for suffix in _INCREASING_SUFFIXES:
        if column.endswith(suffix):
            stem = column[: -len(suffix)]
            if stem in signs:
                return signs[stem], None
    for suffix in _DECREASING_SUFFIXES:
        if column.endswith(suffix):
            stem = column[: -len(suffix)]
            if stem in signs:
                return -int(signs[stem]), None
    if "*" in column or ":" in column or "_x_" in column:
        return 0, ("{0} looks like an interaction; monotone constraint set to 0".format(column))
    for name in sorted(signs, key=len, reverse=True):
        if column.startswith(name + "_"):
            return 0, (
                "{0} is derived from {1} and is not a monotone transform; "
                "monotone constraint set to 0".format(column, name)
            )
    return 0, None


def resolve_monotone_map(
    expected_signs: Dict[str, int],
    columns: List[str],
) -> Dict[str, int]:
    """Map each model-matrix column to -1, 0, or 1.

    Exact names keep their sign. Columns produced by a monotone transform
    (``_log``, ``_sqrt``, ``_boxcox``, ``_yeojohnson``) inherit it; ``_inverse``
    flips it. Dummies, interactions, and other derived columns become 0 and
    emit a warning.
    """
    mapping: Dict[str, int] = {}
    notes: List[str] = []
    for column in columns:
        sign, note = _sign_for_column(column, expected_signs)
        mapping[column] = sign
        if note:
            notes.append(note)
    if notes:
        warnings.warn(
            "expected signs: " + "; ".join(notes),
            UserWarning,
            stacklevel=3,
        )
    return mapping


def predictor_columns(formula: Optional[str], data: pd.DataFrame) -> List[str]:
    """Column order the standard mold path will hand the engine."""
    from py_hardhat import mold

    if not formula or "~" not in formula:
        numeric = [col for col in data.columns if pd.api.types.is_numeric_dtype(data[col])]
        return numeric
    outcome, rhs = [part.strip() for part in formula.split("~", 1)]
    if rhs == ".":
        return [
            col
            for col in data.columns
            if col != outcome and not pd.api.types.is_datetime64_any_dtype(data[col])
        ]
    molded = mold(formula, data)
    return [col for col in molded.predictors.columns if col != "Intercept"]


def spec_with_monotone_constraints(
    spec: Any, expected_signs: Dict[str, int], columns: List[str]
) -> Any:
    """Return ``spec`` with ``monotone_constraints`` set for boosting engines."""
    if not expected_signs or spec is None:
        return spec
    if getattr(spec, "model_type", None) != "boost_tree":
        return spec
    if getattr(spec, "engine", None) not in {"xgboost", "lightgbm", "catboost"}:
        return spec
    if getattr(spec, "mode", "regression") == "classification":
        warnings.warn(
            "expected signs are not applied as monotone constraints in classification mode",
            UserWarning,
            stacklevel=3,
        )
        return spec
    mapping = resolve_monotone_map(expected_signs, columns)
    existing = dict(getattr(spec, "args", {}) or {}).get("monotone_constraints")
    if existing is not None:
        warnings.warn(
            "expected signs replace monotone_constraints already set on the model spec",
            UserWarning,
            stacklevel=3,
        )
    return spec.set_args(monotone_constraints=mapping)


def check_sign_consistency(fit: Any) -> pd.DataFrame:
    """Compare linear coefficient signs with ``fit.expected_signs``.

    Columns: ``variable``, ``expected_sign``, ``estimate``, ``consistent``.
    A row is consistent when the estimate is 0, the expected sign is 0, or
    the signs match. Missing coefficients are inconsistent.
    """
    signs = validate_expected_signs(getattr(fit, "expected_signs", {}) or {})
    rows: List[Dict[str, Any]] = []
    estimates: Dict[str, float] = {}
    if signs:
        try:
            _outputs, coefficients, _stats = fit.extract_outputs()
        except Exception:
            coefficients = None
        if isinstance(coefficients, pd.DataFrame) and "variable" in coefficients.columns:
            value_col = "coefficient" if "coefficient" in coefficients.columns else None
            if value_col is None:
                for candidate in ("estimate", "value"):
                    if candidate in coefficients.columns:
                        value_col = candidate
                        break
            if value_col is not None:
                for _, record in coefficients.iterrows():
                    variable = record["variable"]
                    if variable is None or (isinstance(variable, float) and pd.isna(variable)):
                        continue
                    try:
                        estimates[str(variable)] = float(record[value_col])
                    except (TypeError, ValueError):
                        continue
    for variable, expected in signs.items():
        estimate = estimates.get(variable)
        if estimate is None or pd.isna(estimate):
            consistent = False
        elif expected == 0 or estimate == 0:
            consistent = True
        else:
            consistent = (estimate > 0 and expected > 0) or (estimate < 0 and expected < 0)
        rows.append(
            {
                "variable": variable,
                "expected_sign": expected,
                "estimate": estimate,
                "consistent": consistent,
            }
        )
    return pd.DataFrame(rows, columns=["variable", "expected_sign", "estimate", "consistent"])


def attach_sign_columns(coefficients: pd.DataFrame, signs: Dict[str, int]) -> pd.DataFrame:
    """Add expected_sign and sign_consistent columns when signs were declared."""
    if not signs or coefficients is None or "variable" not in getattr(coefficients, "columns", []):
        return coefficients
    frame = coefficients.copy()
    value_col = "coefficient" if "coefficient" in frame.columns else None
    flags = []
    expected_out = []
    for _, record in frame.iterrows():
        variable = str(record["variable"])
        sign = signs.get(variable)
        expected_out.append(sign if sign is not None else pd.NA)
        if sign is None or value_col is None:
            flags.append(pd.NA)
            continue
        try:
            estimate = float(record[value_col])
        except (TypeError, ValueError):
            flags.append(False)
            continue
        if pd.isna(estimate) or sign == 0 or estimate == 0:
            flags.append(True if not pd.isna(estimate) else False)
        else:
            flags.append(bool((estimate > 0 and sign > 0) or (estimate < 0 and sign < 0)))
    frame["expected_sign"] = expected_out
    frame["sign_consistent"] = flags
    return frame
