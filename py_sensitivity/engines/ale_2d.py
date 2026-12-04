"""
2D Accumulated Local Effects engine.

Computes 2D ALE for feature pairs using the mixed-difference approach
from Apley & Zhu (2020). The 2D ALE isolates the pure interaction effect
between two features after removing each feature's first-order effect.
"""

from typing import Any, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    adapted_predict,
    bin_edges_from_quantiles,
    build_feature_matrix,
    extract_estimator,
    predict_from_fit,
    rebuild_constructed,
)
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
    n_bins: int = 15,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    pairs: Optional[List[Tuple[str, str]]] = None,
    **_unused: Any,
) -> SensitivityResult:
    """Compute 2D ALE for feature pairs.

    Parameters
    ----------
    pairs:
        List of (feature1, feature2) tuples.
    n_bins:
        Number of bins per feature axis.
    """
    if perturb != "baked":
        raise SensitivityError("ale_2d currently supports perturb='baked' only.")

    if bridge.is_raw_path():
        raise IncompatibleMethodError(
            f"ale_2d needs the baked model matrix, which a raw-path time-series "
            f"engine cannot predict from (its date column is not a number). "
            f"Build the 2-D grid by hand with fit.predict() on raw copies of "
            f"the data instead."
        )

    X, y, valid_mask = build_feature_matrix(fit, bridge, data, target)
    estimator = extract_estimator(fit)
    row_data = data.reset_index(drop=True)
    aligned = len(row_data) == len(X)

    if sample_size is not None and len(X) > sample_size:
        rng = np.random.default_rng(random_state)
        idx = rng.choice(len(X), sample_size, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        if aligned:
            row_data = row_data.iloc[idx].reset_index(drop=True)

    binding_map = {b.name: b for b in bindings}

    if pairs is None:
        names = [b.name for b in bindings if b.baked_columns and not b.is_deterministic]
        pairs = [(names[i], names[j]) for i in range(len(names)) for j in range(i + 1, len(names))]

    if not pairs:
        raise SensitivityError("No feature pairs to compute 2D ALE for.")

    all_curves = []
    all_scores = []

    skipped_pairs = []
    empty_shares = {}
    for feat1, feat2 in pairs:
        b1 = binding_map.get(feat1)
        b2 = binding_map.get(feat2)
        col1 = (b1.baked_columns[0] if b1.baked_columns else feat1) if b1 else None
        col2 = (b2.baked_columns[0] if b2.baked_columns else feat2) if b2 else None

        if col1 is None or col2 is None or col1 not in X.columns or col2 not in X.columns:
            skipped_pairs.append((feat1, feat2))
            warnings.warn(
                f"2D ALE: skipping pair ({feat1!r}, {feat2!r}); "
                f"{[n for n, c in ((feat1, col1), (feat2, col2)) if c not in X.columns]} "
                f"did not resolve to a variable of this fit."
            )
            continue

        edges1 = bin_edges_from_quantiles(X[col1].values, n_bins)
        edges2 = bin_edges_from_quantiles(X[col2].values, n_bins)

        rebuild = aligned and rebuild_constructed(bridge, row_data, (col1, col2))

        if len(edges1) < 3 or len(edges2) < 3:
            sparse_cols = [repr(c) for c, e in ((col1, edges1), (col2, edges2)) if len(e) < 3]
            warnings.warn(
                f"Not enough unique values in {', '.join(sparse_cols)} for ALE. "
                f"Skipping pair ({feat1!r}, {feat2!r})."
            )
            continue

        n1 = len(edges1) - 1
        n2 = len(edges2) - 1

        bin_idx1 = np.clip(np.digitize(X[col1].values, edges1), 1, n1)
        bin_idx2 = np.clip(np.digitize(X[col2].values, edges2), 1, n2)

        ale_2d = np.zeros((n1, n2))
        bin_counts = np.zeros((n1, n2))

        for i in range(1, n1 + 1):
            for j in range(1, n2 + 1):
                mask = (bin_idx1 == i) & (bin_idx2 == j)
                if mask.sum() == 0:
                    continue

                X_sub = X.loc[mask].copy()
                bin_counts[i - 1, j - 1] = mask.sum()

                if rebuild:
                    sub = row_data.iloc[np.flatnonzero(mask)].copy()

                    def _corner(v1: float, v2: float, rows: pd.DataFrame = sub) -> np.ndarray:
                        frame = rows.copy()
                        frame[col1] = v1
                        frame[col2] = v2
                        return np.asarray(predict_from_fit(fit, bridge, frame)).ravel()

                    pred_uu = _corner(edges1[i], edges2[j])
                    pred_ul = _corner(edges1[i], edges2[j - 1])
                    pred_lu = _corner(edges1[i - 1], edges2[j])
                    pred_ll = _corner(edges1[i - 1], edges2[j - 1])
                else:
                    X_uu = X_sub.copy()
                    X_uu[col1] = edges1[i]
                    X_uu[col2] = edges2[j]

                    X_ul = X_sub.copy()
                    X_ul[col1] = edges1[i]
                    X_ul[col2] = edges2[j - 1]

                    X_lu = X_sub.copy()
                    X_lu[col1] = edges1[i - 1]
                    X_lu[col2] = edges2[j]

                    X_ll = X_sub.copy()
                    X_ll[col1] = edges1[i - 1]
                    X_ll[col2] = edges2[j - 1]

                    pred_uu = adapted_predict(estimator, X_uu)
                    pred_ul = adapted_predict(estimator, X_ul)
                    pred_lu = adapted_predict(estimator, X_lu)
                    pred_ll = adapted_predict(estimator, X_ll)

                local_effect = np.mean(pred_uu - pred_ul - pred_lu + pred_ll)
                ale_2d[i - 1, j - 1] = local_effect

        # Accumulate the local second-differences into the 2D ALE surface.
        # This must be done out-of-place: an in-place double loop that reads
        # ale_2d[:i+1, :j+1] while writing ale_2d[i, j] re-reads cells it has
        # already overwritten, which corrupts the cumulative sum (the corner
        # cell blows up exponentially). np.cumsum along both axes is the
        # correct, non-aliasing 2D accumulation.
        ale_2d = np.cumsum(np.cumsum(ale_2d, axis=0), axis=1)

        # Only cells that hold observations carry a meaningful value. The
        # centring, importance and spread are count-weighted over those cells,
        # and empty cells are reported as NaN rather than averaged in.
        total_obs = bin_counts.sum()
        non_empty = bin_counts > 0
        if total_obs > 0:
            weights = bin_counts / total_obs
            ale_2d -= np.sum(ale_2d * weights)
        empty_share = float(1.0 - non_empty.mean())
        empty_shares[f"{feat1}:{feat2}"] = empty_share
        ale_2d = np.where(non_empty, ale_2d, np.nan)

        pair_label = f"{feat1}:{feat2}"
        centers1 = (edges1[:-1] + edges1[1:]) / 2
        centers2 = (edges2[:-1] + edges2[1:]) / 2

        rows = []
        for i in range(n1):
            for j in range(n2):
                rows.append(
                    {
                        "feature": pair_label,
                        "feature_1": feat1,
                        "feature_2": feat2,
                        "baked_feature": col1,
                        "baked_feature_2": col2,
                        "feature_value": float(centers1[i]),
                        "feature_value_2": float(centers2[j]),
                        "effect": float(ale_2d[i, j]),
                        "n_samples": int(bin_counts[i, j]),
                        "observation_id": -1,
                        "method": "ale_2d",
                    }
                )
        all_curves.append(pd.DataFrame(rows))

        if total_obs > 0:
            importance = float(np.sum(np.abs(np.nan_to_num(ale_2d)) * weights))
            centre = float(np.sum(np.nan_to_num(ale_2d) * weights))
            spread = float(np.sqrt(np.sum(((np.nan_to_num(ale_2d) - centre) ** 2) * weights)))
        else:
            importance, spread = 0.0, float("nan")
        all_scores.append(
            {
                "feature": pair_label,
                "feature_1": feat1,
                "feature_2": feat2,
                "baked_feature": f"{col1},{col2}",
                "importance": importance,
                "importance_std": spread,
                "n_samples_used": int(total_obs),
                "empty_cell_share": empty_share,
                "method": "ale_2d",
            }
        )

    scores_df = pd.DataFrame(all_scores) if all_scores else pd.DataFrame()
    curves_df = pd.concat(all_curves, ignore_index=True) if all_curves else pd.DataFrame()

    return SensitivityResult(
        method="ale_2d",
        perturb=perturb,
        scores=scores_df,
        curves=curves_df,
        metadata={
            "n_bins": n_bins,
            "sample_size": sample_size,
            "random_state": random_state,
            "n_pairs": len(all_scores),
            "skipped_pairs": skipped_pairs,
            "empty_cell_share": empty_shares,
            "n_observations": len(X),
        },
    )
