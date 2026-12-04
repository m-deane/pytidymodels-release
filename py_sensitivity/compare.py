"""
Multi-fit sensitivity comparison.

Provides ``compare_sensitivity()`` — a free function that runs the same
sensitivity method against multiple fits and concatenates the results with
a ``model_id`` (and optional ``group``) column. Used by:

- :meth:`NestedWorkflowFit.sensitivity` — one row per group
- :meth:`WorkflowSet.sensitivity` — one row per workflow
- :meth:`NestedModelFit.sensitivity` — one row per group (model-level path)

The comparison result is still a single :class:`SensitivityResult`: the
dispatch is done here, the individual engines are unchanged.
"""

from typing import Any, Dict, Optional, Sequence
import warnings

import numpy as np
import pandas as pd

from py_sensitivity.core import sensitivity as _sensitivity
from py_sensitivity.result import SensitivityResult, _categorize, _rank_finite

# Methods for which a cross-group / cross-model aggregate makes sense.
# Morris mu_star is scale-sensitive, so we don't average it. Elasticity is
# unit-free but still per-model-specific, so we skip aggregation for it too.
_AGGREGATABLE_METHODS = frozenset({"pfi", "pdp", "ice", "ale"})


def compare_sensitivity(
    fits: Dict[str, Any],
    data: pd.DataFrame,
    method: str = "pfi",
    *,
    label: str = "model_id",
    aggregate: str = "mean",
    include_aggregate: bool = True,
    allow_partial_aggregate: bool = False,
    data_selector: Optional[Any] = None,
    **kwargs: Any,
) -> SensitivityResult:
    """
    Run sensitivity on a dict of fits and merge the results.

    Parameters
    ----------
    fits:
        Mapping from label -> fitted object (``ModelFit`` or ``WorkflowFit``).
    data:
        Evaluation DataFrame passed to each per-fit sensitivity call.
    method:
        Sensitivity method. Forwarded to the dispatcher.
    label:
        The column name used to identify each fit in the result. Must be
        one of ``'model_id'`` (default) or ``'group'``. ``model_id`` is the
        WorkflowSet convention; ``group`` is the nested convention.
    aggregate:
        How to collapse per-fit scores into a single aggregate row when
        ``include_aggregate=True``. One of ``'mean'``, ``'median'``,
        ``'max'``. Aggregation is only performed for methods where it's
        meaningful (see :data:`_AGGREGATABLE_METHODS`); Morris and
        elasticity never produce an aggregate row.
    include_aggregate:
        Whether to append a special row per feature tagged
        ``<label>='__aggregate__'`` with the cross-fit summary.
    allow_partial_aggregate:
        Default ``False`` — only features that appear in EVERY successful
        fit are included in the aggregate row. This is the safe default
        when fits may have different preprocessors (e.g. ``"y ~ x1 + x2"``
        vs ``"y ~ log(x1) + x2"``) that produce different user-facing
        feature names; silently averaging partial-coverage features would
        mislead a cross-model comparison. Pass ``True`` to include every
        feature that appears in any fit; the aggregate row then carries an
        ``n_fits_included`` metadata field so consumers can see how many
        fits each feature came from. A warning is emitted listing the
        features dropped under the default.
    data_selector:
        Optional callable ``(label, fit, data) -> subset_df`` to filter
        ``data`` per fit. Used by ``NestedWorkflowFit.sensitivity()`` to
        pass only the rows belonging to each group.
    **kwargs:
        Forwarded to the dispatcher (``variables``, ``perturb``,
        ``n_repeats``, etc.).

    Notes
    -----
    ``metadata['perturb_by_fit']`` maps each successful fit label to the
    perturb strategy it used. ``result.perturb`` is that strategy when all
    fits agree and ``'mixed'`` (with a ``UserWarning``) when they differ.
    """
    if label not in ("model_id", "group"):
        raise ValueError(f"label must be 'model_id' or 'group', got {label!r}")

    if aggregate not in ("mean", "median", "max"):
        raise ValueError(f"aggregate must be 'mean', 'median', or 'max', got {aggregate!r}")

    if not fits:
        raise ValueError("compare_sensitivity requires at least one fit")

    scores_frames = []
    curves_frames = []
    metadata_per_fit: Dict[str, Any] = {}
    failed_fits: Dict[str, str] = {}
    perturb_by_fit: Dict[str, str] = {}

    for fit_label, fit in fits.items():
        if data_selector is not None:
            fit_data = data_selector(fit_label, fit, data)
        else:
            fit_data = data

        if fit_data is None or len(fit_data) == 0:
            continue

        try:
            result = _sensitivity(fit, fit_data, method=method, **kwargs)
        except Exception as exc:
            # One unfittable group or an engine error for a single model
            # shouldn't nuke the whole cross-fit comparison. Record the
            # failure and move on; the caller gets partial results with a
            # warning and a failed_fits metadata entry listing the skipped
            # labels and their error messages.
            failed_fits[str(fit_label)] = f"{type(exc).__name__}: {exc}"
            warnings.warn(
                f"compare_sensitivity: skipping fit {fit_label!r} — {exc}",
                UserWarning,
                stacklevel=2,
            )
            continue

        scores = result.scores.copy()
        scores[label] = fit_label
        scores_frames.append(scores)

        if result.curves is not None and not result.curves.empty:
            curves = result.curves.copy()
            curves[label] = fit_label
            curves_frames.append(curves)

        metadata_per_fit[str(fit_label)] = result.metadata
        perturb_by_fit[str(fit_label)] = result.perturb

    if not scores_frames:
        raise ValueError(
            "compare_sensitivity produced no results — every fit failed or "
            "returned empty data. Check data_selector and per-fit errors in "
            f"metadata['failed_fits']: {failed_fits}"
        )

    # Align frames to a common column set before concat to avoid dtype
    # mismatches when different engines return different optional columns.
    all_cols = list(dict.fromkeys(col for df in scores_frames for col in df.columns))
    scores_frames = [df.reindex(columns=all_cols) for df in scores_frames]
    all_scores = pd.concat(scores_frames, ignore_index=True)
    if curves_frames:
        curve_cols = list(dict.fromkeys(col for df in curves_frames for col in df.columns))
        curves_frames = [df.reindex(columns=curve_cols) for df in curves_frames]
    all_curves = pd.concat(curves_frames, ignore_index=True) if curves_frames else None

    # Aggregate row
    dropped_features: list = []
    aggregate_built = False
    if include_aggregate and method in _AGGREGATABLE_METHODS:
        aggregate_row, dropped_features = _build_aggregate_scores(
            all_scores,
            label,
            aggregate,
            method,
            fits,
            n_fits_succeeded=len(scores_frames),
            allow_partial=allow_partial_aggregate,
        )
        if not aggregate_row.empty:
            all_scores = pd.concat([all_scores, aggregate_row], ignore_index=True)
            aggregate_built = True
    if "n_fits_included" in all_scores.columns:
        # Per-fit rows carry no count; keep the column integer after concat.
        all_scores["n_fits_included"] = all_scores["n_fits_included"].astype("Int64")

    distinct_perturb = set(perturb_by_fit.values())
    if len(distinct_perturb) == 1:
        perturb_used = next(iter(distinct_perturb))
    else:
        perturb_used = "mixed"
        warnings.warn(
            f"compare_sensitivity: fits used different perturb strategies "
            f"{perturb_by_fit}; result.perturb is 'mixed'.",
            UserWarning,
            stacklevel=2,
        )

    # Carry n_repeats when every fit used the same value, so
    # confidence_intervals() on the merged result uses it.
    repeats = {m.get("n_repeats") for m in metadata_per_fit.values()}
    shared_n_repeats = repeats.pop() if len(repeats) == 1 else None

    return SensitivityResult(
        method=method,
        perturb=perturb_used or kwargs.get("perturb") or "baked",
        scores=all_scores,
        curves=all_curves,
        metadata={
            "label_column": label,
            "n_fits": len(fits),
            "n_fits_succeeded": len(scores_frames),
            "n_fits_failed": len(failed_fits),
            "failed_fits": failed_fits,
            "per_fit_metadata": metadata_per_fit,
            "perturb_by_fit": perturb_by_fit,
            "aggregate": aggregate if aggregate_built else None,
            "n_repeats": shared_n_repeats,
            "aggregate_partial_coverage_dropped": dropped_features,
            "aggregate_allow_partial": allow_partial_aggregate,
        },
    )


def _build_aggregate_scores(
    all_scores: pd.DataFrame,
    label: str,
    aggregate: str,
    method: str,
    fits: Dict[str, Any],
    *,
    n_fits_succeeded: int,
    allow_partial: bool,
) -> tuple:
    """
    Compute a per-feature aggregate row across fits.

    Returns ``(aggregate_rows_df, dropped_features_list)``. When
    ``allow_partial`` is False (the default), features that aren't
    present in every successful fit are dropped from the aggregate and
    returned in ``dropped_features_list`` so the caller can surface them
    via a warning. When ``allow_partial`` is True, every feature is
    aggregated and the aggregate row carries an ``n_fits_included``
    column documenting partial coverage.
    """
    if all_scores.empty:
        return all_scores, []

    # Guard against feature-name collisions across models: if the same
    # user-facing feature name maps to different baked columns in different
    # fits, warn that the aggregate may be misleading.
    if "baked_feature" in all_scores.columns and label in all_scores.columns:
        _baked_per_feat = all_scores.groupby("feature")["baked_feature"].nunique()
        collisions = _baked_per_feat[_baked_per_feat > 1].index.tolist()
        if collisions:
            warnings.warn(
                f"compare_sensitivity: feature name(s) {collisions[:5]} map to "
                f"different baked columns across fits. The cross-fit aggregate "
                f"averages their importance scores, which may be misleading when "
                f"the same raw feature is preprocessed differently per model.",
                UserWarning,
                stacklevel=3,
            )

    grouped = all_scores.groupby("feature", sort=False)
    # Per-feature count of distinct fits that contributed a score. Uses
    # the label column (model_id or group) since that's the canonical fit
    # identifier; falls back to row count if the label column is absent.
    if label in all_scores.columns:
        fits_per_feature = grouped[label].nunique()
    else:
        fits_per_feature = grouped.size()

    features_all = list(fits_per_feature.index)
    dropped = [f for f in features_all if int(fits_per_feature[f]) < n_fits_succeeded]

    if dropped and not allow_partial:
        warnings.warn(
            f"compare_sensitivity: {len(dropped)} feature(s) did not appear "
            f"in every fit and were dropped from the cross-fit aggregate "
            f"(use allow_partial_aggregate=True to include them). Dropped: "
            f"{dropped[:10]}{' ...' if len(dropped) > 10 else ''}",
            UserWarning,
            stacklevel=3,
        )
        features_to_agg = [f for f in features_all if f not in set(dropped)]
    else:
        features_to_agg = features_all

    if not features_to_agg:
        return pd.DataFrame(), dropped

    if aggregate == "mean":
        importance_agg = grouped["importance"].mean()
    elif aggregate == "median":
        importance_agg = grouped["importance"].median()
    else:  # max
        importance_agg = grouped["importance"].max()

    importance_std = grouped["importance"].std()

    rows = []
    for feature in features_to_agg:
        row = {
            "feature": feature,
            "baked_feature": feature,
            "importance": float(importance_agg[feature]),
            "importance_std": (
                float(importance_std[feature])
                if not pd.isna(importance_std[feature])
                else float("nan")
            ),
            # Per-fit sample size: report the MEAN across fits (typical samples
            # used per fit), not the sum. Summing would report N_fits x per-fit
            # count, which consumers misread as evidential weight (F-027).
            "n_samples_used": int(round(grouped["n_samples_used"].mean().get(feature, 0))),
            label: "__aggregate__",
            "model": f"aggregate_{aggregate}",
        }
        if allow_partial:
            row["n_fits_included"] = int(fits_per_feature[feature])
        rows.append(row)

    # The aggregate rows form their own '__aggregate__' group (mirroring how
    # each per-fit result's own rows are ranked within that fit) — rank and
    # importance_category must be computed HERE, scoped to the aggregate
    # importance just calculated above. Without this, these rows are left
    # without a "rank" column; since the per-fit frames concatenated ahead of
    # them already populate "rank", SensitivityResult._normalize_scores sees
    # the column already exists and skips (re-)computing it for the combined
    # frame, so the aggregate rows would end up with rank=NaN and an
    # importance-independent row order (whatever order groupby("feature",
    # sort=False) first saw the feature names in).
    aggregate_df = pd.DataFrame(rows)
    if not aggregate_df.empty:
        aggregate_df = aggregate_df.sort_values("importance", ascending=False).reset_index(
            drop=True
        )
        aggregate_df["rank"] = _rank_finite(aggregate_df["importance"])
        aggregate_df["importance_category"] = _categorize(
            aggregate_df["rank"], len(aggregate_df), aggregate_df["importance"]
        )

    return aggregate_df, dropped
