"""
Friedman's H-statistic as a ``method='h_statistic'`` engine.

Scores each feature pair by H², the share of the joint partial-dependence
variance that the two features' separate effects do not explain. The
unnormalised ``interaction_variance`` is reported next to it because H² is a
ratio and has no noise floor. See :func:`py_sensitivity.h_statistic.h_statistic`.
"""

from typing import Any, List, Optional, Tuple

import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import model_label
from py_sensitivity.exceptions import IncompatibleMethodError, SensitivityError
from py_sensitivity.preprocess import PreprocessBridge, VariableBinding
from py_sensitivity.result import SensitivityResult


def run(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    *,
    perturb: str = "baked",
    grid_resolution: int = 20,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    pairs: Optional[List[Tuple[str, str]]] = None,
    **_unused: Any,
) -> SensitivityResult:
    """
    H² for feature pairs (user-facing variable names).

    Parameters
    ----------
    pairs:
        ``(feature_1, feature_2)`` tuples. ``None`` scores every unique pair
        of the resolved variables, which costs ``grid_resolution**2``
        prediction passes per pair.
    grid_resolution:
        Grid points per feature for the partial dependences.
    """
    from py_sensitivity.h_statistic import h_statistic

    if perturb != "baked":
        raise SensitivityError("h_statistic currently supports perturb='baked' only.")
    if bridge.is_raw_path():
        raise IncompatibleMethodError(
            "h_statistic needs the baked model matrix, which a raw-path "
            "time-series engine cannot predict from (its date column is not a "
            "number). Build the 2-D grid by hand with fit.predict() on raw "
            "copies of the data instead."
        )

    binding_map = {b.name: b for b in bindings}
    if pairs is None:
        names = [b.name for b in bindings if b.baked_columns and not b.is_deterministic]
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]
    if not pairs:
        raise SensitivityError("No feature pairs to compute the H-statistic for.")

    baked_pairs = []
    labels = {}
    for f1, f2 in pairs:
        b1, b2 = binding_map.get(f1), binding_map.get(f2)
        c1 = b1.baked_columns[0] if b1 and b1.baked_columns else f1
        c2 = b2.baked_columns[0] if b2 and b2.baked_columns else f2
        baked_pairs.append((c1, c2))
        labels[(c1, c2)] = (f1, f2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame = h_statistic(
            fit,
            data,
            baked_pairs,
            target=target,
            bridge=bridge,
            grid_resolution=grid_resolution,
            sample_size=sample_size,
            random_state=random_state,
        )
    for w in caught:
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)

    lbl = model_label(fit)
    rows = []
    for _, r in frame.iterrows():
        f1, f2 = labels[(r["feature_1"], r["feature_2"])]
        rows.append(
            {
                "feature": f"{f1}:{f2}",
                "feature_1": f1,
                "feature_2": f2,
                "baked_feature": f"{r['feature_1']},{r['feature_2']}",
                "importance": float(r["h_squared"]),
                "h_squared": float(r["h_squared"]),
                "h_stat": float(r["h_stat"]),
                "interaction_variance": float(r["interaction_variance"]),
                "n_samples_used": int(r["n_samples"]),
                "model": lbl,
            }
        )

    return SensitivityResult(
        method="h_statistic",
        perturb=perturb,
        scores=pd.DataFrame(rows),
        curves=None,
        metadata={
            "grid_resolution": grid_resolution,
            "sample_size": sample_size,
            "random_state": random_state,
            "n_pairs": len(rows),
        },
    )
