"""What a relationship curve (PDP / ICE / ALE) needs beside its line.

The curve alone does not say what is predicted, where the model actually saw
data, or whether the feature moves with another input. This module supplies the
three: the outcome name for the y-axis title, the observed feature values for
a rug under the curve, and the library's method-suitability caveats
(``py_sensitivity.sensitivity_caveats``) narrowed to the plotted feature.
"""

import logging
import re
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# The rug is a picture of where the rows sit, not a data export.
MAX_OBSERVED_VALUES = 500
# Partners named in the correlation caveat, strongest first.
MAX_RELATED_FEATURES = 3

_PLAIN_NAME = re.compile(r"[A-Za-z_][\w.]*")
_METHODS = {"PDP": "pdp", "ICE": "ice", "ALE": "ale"}


def outcome_name(wf_fit: Any) -> Optional[str]:
    """Outcome column of a fitted workflow: the left side of its formula.

    None for a transformed or multi-column left side, which is not one column
    an axis title can name.
    """
    formula = getattr(wf_fit, "formula", None)
    if not isinstance(formula, str) or "~" not in formula:
        return None
    outcome = formula.split("~", 1)[0].strip()
    return outcome if _PLAIN_NAME.fullmatch(outcome) else None


def formula_predictors(wf_fit: Any) -> List[str]:
    """Plain columns named on the right side of the fit's formula (none for ``y ~ .``)."""
    formula = getattr(wf_fit, "formula", None)
    if not isinstance(formula, str) or "~" not in formula:
        return []
    terms = [term.strip() for term in formula.split("~", 1)[1].split("+")]
    return [term for term in terms if _PLAIN_NAME.fullmatch(term)]


def observed_values(rows: pd.DataFrame, variable: str, sample_size: int) -> List[float]:
    """Observed values of ``variable`` in the rows a curve was computed on.

    The same seeded sample the curve uses (``sample_size`` rows, seed 42), so
    the rug shows exactly the rows behind the line. Missing and non-finite
    values are left out; at most ``MAX_OBSERVED_VALUES`` values are returned.
    """
    if variable not in rows.columns or not pd.api.types.is_numeric_dtype(rows[variable]):
        return []
    size = max(1, min(int(sample_size), MAX_OBSERVED_VALUES))
    sample = rows.sample(n=size, random_state=42) if len(rows) > size else rows
    values = pd.to_numeric(sample[variable], errors="coerce").to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    return [float(v) for v in np.sort(values)]


def _scan_features(
    wf_fit: Any, rows: pd.DataFrame, variable: str, outcome: Optional[str]
) -> List[str]:
    """Numeric inputs to scan: the formula's columns when it names them, else every one."""
    numeric = [
        c for c in rows.columns if c != outcome and pd.api.types.is_numeric_dtype(rows[c].dtype)
    ]
    named = [c for c in formula_predictors(wf_fit) if c in numeric]
    features = named if len(named) >= 2 and variable in named else numeric
    return features if variable in features else []


def curve_caveats(
    wf_fit: Any, rows: pd.DataFrame, variable: str, plot_type: str, n_bins: Optional[int] = None
) -> List[Dict[str, Any]]:
    """Library caveats for this curve, each as ``{"code", "message"}``.

    A correlation caveat is kept only when it concerns the plotted feature and
    then names the inputs that move with it. Any failure of the scan gives no
    caveats: the curve itself is unaffected.
    """
    method = _METHODS.get(str(plot_type).upper())
    if method is None:
        return []
    try:
        from py_sensitivity.caveats import sensitivity_caveats

        outcome = outcome_name(wf_fit)
        found = sensitivity_caveats(
            method,
            rows,
            features=_scan_features(wf_fit, rows, variable, outcome) or [variable],
            target=outcome,
            n_bins=n_bins,
        )
    except Exception as exc:  # pragma: no cover - defensive: never fail the curve
        logger.warning(f"Relationship caveats could not be computed for {variable!r}: {exc}")
        return []

    caveats: List[Dict[str, Any]] = []
    for caveat in found:
        code = str(caveat.get("code") or "")
        if code != "correlated_features":
            caveats.append({"code": code, "message": str(caveat.get("message") or "")})
            continue
        pairs = caveat.get("pairs") or []
        related = [
            {"feature": str(b if a == variable else a), "correlation": round(float(r), 2)}
            for a, b, r in pairs
            if variable in (a, b)
        ]
        if related:
            shown = related[:MAX_RELATED_FEATURES]
            names = ", ".join(f"{p['feature']} (correlation {p['correlation']:.2f})" for p in shown)
            more = len(related) - len(shown)
            also = f" and {more} more" if more > 0 else ""
            caveats.append(
                {
                    "code": code,
                    "related": related,
                    "message": (
                        f"{variable} moves closely with {names}{also} in these rows. "
                        f"A {plot_type} curve changes {variable} while the other inputs stay "
                        "fixed, so parts of it describe combinations that do not occur in "
                        "the data. The ALE plot type is the safer reading here."
                    ),
                }
            )
        elif int(caveat.get("n_pairs") or 0) > len(pairs):
            # More pairs than the library lists: the plotted feature may be in one.
            caveats.append({"code": code, "message": str(caveat.get("message") or "")})
    return caveats


def relationship_context(
    wf_fit: Any,
    rows: pd.DataFrame,
    variable: str,
    plot_type: str,
    sample_size: int,
    n_bins: Optional[int] = None,
) -> Dict[str, Any]:
    """Outcome name, rug values and caveats for one model-computed curve."""
    return {
        "outcome": outcome_name(wf_fit),
        "observed_values": observed_values(rows, variable, sample_size),
        "caveats": curve_caveats(wf_fit, rows, variable, plot_type, n_bins=n_bins),
    }
