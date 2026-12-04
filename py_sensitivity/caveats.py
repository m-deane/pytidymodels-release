"""Deterministic method-suitability caveats for sensitivity results.

``sensitivity_caveats`` returns the warnings a reader (or an agent relaying the
result) must not lose: permutation importance and PDP/ICE misbehave with highly
correlated features, ALE bins need enough rows, and small samples give unstable
rankings. They are rule-based, so a narrator can repeat them verbatim.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

_CORR_SENSITIVE = {"pfi", "pdp", "ice", "morris", "oat", "tornado", "elasticity"}
# Bounds on the correlation scan, which runs by default on every sensitivity()
# call: a p x p matrix is built only up to MAX_CORR_FEATURES columns, and at most
# MAX_CORR_PAIRS of the strongest pairs are kept (``n_pairs`` gives the total).
MAX_CORR_FEATURES = 500
MAX_CORR_PAIRS = 50


def sensitivity_caveats(
    method: str,
    data: pd.DataFrame,
    features: Optional[Sequence[str]] = None,
    target: Optional[str] = None,
    n_bins: Optional[int] = None,
    corr_threshold: float = 0.8,
    min_rows: int = 100,
    min_rows_per_bin: int = 10,
) -> List[Dict[str, Any]]:
    """Caveats that apply to ``method`` run on ``data``.

    Args:
        method: Sensitivity method name (``pfi``, ``pdp``, ``ice``, ``ale``, ...).
        data: Evaluation data.
        features: Variables analysed; defaults to all numeric columns except ``target``.
        target: Outcome column, excluded from the correlation scan.
        n_bins: ALE bin count, when known.
        corr_threshold: |correlation| at or above which a pair is reported.
        min_rows: Row count below which ``small_sample`` is reported.
        min_rows_per_bin: Minimum average rows per ALE bin.

    Returns:
        List of ``{"code", "message", ...}`` dicts; empty when nothing applies.
    """
    out: List[Dict[str, Any]] = []
    n = int(len(data))
    if n < min_rows:
        out.append(
            {
                "code": "small_sample",
                "message": f"Only {n} rows; rankings and curves can change with a different sample.",
            }
        )

    if method in _CORR_SENSITIVE:
        cols = [
            c
            for c in (features if features else data.columns)
            if c in data.columns and c != target and pd.api.types.is_numeric_dtype(data[c])
        ]
        if len(cols) > MAX_CORR_FEATURES:
            out.append(
                {
                    "code": "correlation_scan_skipped",
                    "message": f"{len(cols)} numeric features exceed the correlation scan "
                    f"limit of {MAX_CORR_FEATURES}; correlated features were not checked, "
                    "and correlation can still distort this method.",
                }
            )
            cols = []
        pairs: List[tuple] = []
        n_pairs = 0
        if len(cols) >= 2:
            corr = data[cols].corr().abs().to_numpy()
            iu, ju = np.triu_indices(len(cols), k=1)
            vals = corr[iu, ju]
            hit = np.flatnonzero(~np.isnan(vals) & (vals >= corr_threshold))
            n_pairs = int(hit.size)
            top = hit[np.argsort(-vals[hit], kind="stable")[:MAX_CORR_PAIRS]]
            pairs = [(cols[iu[k]], cols[ju[k]], float(vals[k])) for k in top]
            if pairs:
                shown = ", ".join(f"{a}~{b} ({r:.2f})" for a, b, r in pairs[:5])
                if method == "pfi":
                    why = (
                        "permutation importance is split or understated across correlated "
                        "features, so individual ranks are unreliable"
                    )
                elif method == "morris":
                    why = (
                        "Morris moves each input over its own min to max range independently, "
                        "so it scores combinations of these inputs that never occur in the data"
                    )
                elif method == "oat":
                    why = (
                        "OAT moves one feature with the others held fixed, so it scores "
                        "combinations of these features that never occur in the data"
                    )
                elif method in ("tornado", "elasticity"):
                    why = (
                        "This shock moves one feature with the others held fixed, so it "
                        "scores combinations of these features that never occur in the data"
                    )
                else:
                    why = (
                        "PDP/ICE vary one feature with the others fixed, which creates "
                        "combinations that never occur in the data; prefer ALE"
                    )
                out.append(
                    {
                        "code": "correlated_features",
                        "pairs": [list(p) for p in pairs],
                        "n_pairs": n_pairs,
                        "message": f"Highly correlated features: {shown}. {why}.",
                    }
                )

    if method == "ale" and n_bins:
        per_bin = n / n_bins
        if per_bin < min_rows_per_bin:
            out.append(
                {
                    "code": "sparse_ale_bins",
                    "message": f"{n} rows over {n_bins} bins is ~{per_bin:.1f} rows per bin; "
                    f"reduce n_bins (aim for >= {min_rows_per_bin} per bin).",
                }
            )
    return out
