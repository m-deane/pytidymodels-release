"""Profile an outcome column as count, binary, continuous, or intermittent."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

_MODEL_TYPES = ("count", "binary", "continuous", "intermittent")


def suggest_model_type(data: pd.DataFrame, outcome: str) -> Dict[str, Any]:
    """Return ``{"model_type": ..., "evidence": ...}``.

    Rules, applied in order to the non-missing outcome values:

    * two or fewer distinct values → ``binary``
    * non-negative integers with at least 30% zeros → ``intermittent``
    * other non-negative integers → ``count``
    * anything else → ``continuous``
    """
    if outcome not in data.columns:
        raise ValueError(
            "outcome column {0!r} is not in the data. Columns: {1}".format(
                outcome, list(data.columns)
            )
        )
    y = data[outcome].dropna()
    if len(y) == 0:
        raise ValueError("outcome column {0!r} has no non-missing values".format(outcome))

    n_unique = int(pd.Series(y).nunique(dropna=True))
    evidence: Dict[str, Any] = {"n": int(len(y)), "n_unique": n_unique}
    if n_unique <= 2:
        evidence["rule"] = "n_unique <= 2"
        return {"model_type": "binary", "evidence": evidence}

    numeric = pd.to_numeric(pd.Series(y), errors="coerce")
    finite = numeric.dropna()
    if len(finite) == 0:
        evidence["rule"] = "non-numeric"
        return {"model_type": "continuous", "evidence": evidence}

    values = finite.to_numpy(dtype=float)
    integer_like = bool(np.all(np.isclose(values, np.round(values))))
    nonnegative = bool(np.nanmin(values) >= 0)
    zero_share = float(np.mean(values == 0))
    evidence.update(
        {
            "integer_like": integer_like,
            "nonnegative": nonnegative,
            "zero_share": zero_share,
        }
    )
    if integer_like and nonnegative and zero_share >= 0.3:
        evidence["rule"] = "nonnegative integers with zero_share >= 0.3"
        return {"model_type": "intermittent", "evidence": evidence}
    if integer_like and nonnegative:
        evidence["rule"] = "nonnegative integers"
        return {"model_type": "count", "evidence": evidence}
    evidence["rule"] = "not a non-negative integer series"
    return {"model_type": "continuous", "evidence": evidence}


def known_model_types():
    """The four labels ``suggest_model_type`` can return."""
    return _MODEL_TYPES
