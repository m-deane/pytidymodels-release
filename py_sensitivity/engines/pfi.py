"""
Permutation Feature Importance (PFI) engine.

Wraps ``sklearn.inspection.permutation_importance``, with two extensions:

1. **Recipe-aware variable rollup.** When a workflow uses a recipe, the
   sklearn estimator sees baked columns (``sales_lag_7``, ``sales_lag_14``,
   ...). PFI is computed per baked column and then rolled up to user-facing
   variable names via :class:`py_sensitivity.preprocess.PreprocessBridge`,
   so that ``feature='sales'`` reports the combined importance of all
   sales-derived columns.

2. **Strategy 'raw' vs 'baked'.** Default is ``'baked'`` (cheap shuffle on
   the model matrix). ``'raw'`` re-bakes after permuting each raw input,
   which is required when downstream lag/rolling features must stay
   coherent. Raw mode is significantly slower.

3. **Feature level 'original' vs 'derived'** (``feature_level=``), mirroring
   R ``important::importance_perm``. ``'original'`` (default) reports one row
   per original predictor: a factor that ``step_dummy`` expands into
   ``g_a/g_b/g_c`` is one row ``g``. On recipe workflows whose steps are
   row-wise (no lag/rolling history) the raw column is permuted and the
   recipe re-baked, so columns built from several inputs (interactions)
   see exactly one input shuffled. ``'derived'`` permutes each baked model
   column on its own and, with ``rollup=True`` (default), sums the per-column
   drops into the parent predictor using the prepped recipe's
   derived-to-parent map (``PreprocessBridge.derived_parent_map``). The
   outcome is never reported as a feature.
"""

from typing import Any, Dict, List, Optional, Sequence

import hashlib
import warnings

import numpy as np
import pandas as pd

from py_sensitivity.engines._common import (
    adapted_score,
    build_feature_matrix,
    extract_estimator,
    estimator_feature_columns,
    model_label as _model_label,
    predict_from_fit as _predict,
)
from py_sensitivity.exceptions import SensitivityError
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
    n_repeats: int = 10,
    sample_size: Optional[int] = None,
    random_state: Optional[int] = 42,
    n_jobs: int = 1,
    metric: Optional[str] = None,
    groups: Optional[Dict[str, Sequence[str]]] = None,
    feature_level: str = "original",
    rollup: bool = True,
    **_unused: Any,
) -> SensitivityResult:
    """
    Compute permutation feature importance for the given fit.

    Parameters
    ----------
    fit:
        ``ModelFit`` or ``WorkflowFit``. The bridge handles whichever it is.
    bridge:
        Preconstructed :class:`PreprocessBridge` for this fit.
    data:
        Raw evaluation DataFrame (must contain ``target``).
    target:
        Name of the outcome column in ``data``.
    bindings:
        Resolved variable bindings. PFI is reported one row per binding.
    perturb:
        ``'baked'`` (default) shuffles the baked feature matrix directly.
        ``'raw'`` shuffles the raw column then re-bakes through the recipe.
        Raw mode requires a history buffer for any lag/rolling steps.
    n_repeats:
        Number of permutation repeats per feature.
    sample_size:
        If set, randomly subsample ``data`` to this many rows before
        computing importance (useful for large datasets).
    random_state:
        Seed forwarded to sklearn for reproducibility.
    n_jobs:
        Accepted for API compatibility but ignored: permutations run
        sequentially. Any value other than ``1``/``None`` emits a
        ``UserWarning``; ``metadata['n_jobs']`` records the effective value (1).
    metric:
        Sklearn scoring string; ``None`` scores R^2. The short names
        ``'r_squared'``, ``'mse'``, ``'neg_mse'``, ``'rmse'`` and
        ``'neg_rmse'`` map to ``'r2'``, ``'neg_mean_squared_error'`` and
        ``'neg_root_mean_squared_error'`` on both strategies. ``'baked'``
        accepts any other sklearn scorer name; ``'raw'`` supports those 3.
    groups:
        Optional ``{"name": [raw columns...]}``. Members are permuted
        together and reported as one row. Columns that are not listed keep
        the derived-family row the bindings already produce.
    feature_level:
        ``'original'`` (default): one row per original predictor; on
        row-wise recipes the raw column is permuted before baking.
        ``'derived'``: permute each baked model column separately.
    rollup:
        Only for ``feature_level='derived'``. ``True`` (default) sums the
        derived-column importances into their parent predictor (dummy
        columns roll up to their factor); ``False`` returns one row per
        derived column with a ``parent`` column.
    """
    if n_jobs not in (None, 1):
        warnings.warn(
            f"pfi: n_jobs={n_jobs!r} is ignored; permutations run sequentially "
            "(metadata['n_jobs'] records 1).",
            UserWarning,
            stacklevel=2,
        )
    if perturb not in ("baked", "raw"):
        raise SensitivityError(f"Unknown perturb strategy: {perturb!r}. Use 'baked' or 'raw'.")
    if feature_level not in ("original", "derived"):
        raise SensitivityError(
            f"Unknown feature_level={feature_level!r}. Use 'original' or 'derived'."
        )
    if feature_level == "derived" and groups:
        raise SensitivityError(
            "groups= applies to feature_level='original'; derived-level PFI "
            "scores each baked column and rolls it up to its parent."
        )
    if feature_level == "derived" and perturb == "raw":
        raise SensitivityError(
            "feature_level='derived' permutes baked model columns; use "
            "perturb='baked' (raw perturbation is original-level by definition)."
        )

    metric = _canonical_metric(metric)

    # Subsample if requested
    if sample_size is not None and len(data) > sample_size:
        data = data.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    if target not in data.columns:
        raise SensitivityError(
            f"Target column '{target}' not found in evaluation data. "
            f"Available columns: {list(data.columns)[:20]}"
        )

    survival_cols = _survival_columns(fit)
    if survival_cols is not None:
        scores_df = _run_survival(
            fit=fit,
            data=data,
            time_col=survival_cols[0],
            event_col=survival_cols[1],
            bindings=bindings,
            n_repeats=n_repeats,
            random_state=random_state,
            metric=metric,
        )
        metric = "concordance"
    elif perturb == "baked":
        scores_df = _run_baked(
            fit=fit,
            bridge=bridge,
            data=data,
            target=target,
            bindings=bindings,
            n_repeats=n_repeats,
            random_state=random_state,
            n_jobs=n_jobs,
            metric=metric,
            groups=groups,
            feature_level=feature_level,
            rollup=rollup,
        )
    else:
        scores_df = _run_raw(
            fit=fit,
            bridge=bridge,
            data=data,
            target=target,
            bindings=bindings,
            n_repeats=n_repeats,
            random_state=random_state,
            metric=metric,
            groups=groups,
        )

    metadata = {
        "n_repeats": n_repeats,
        "random_state": random_state,
        "sample_size": sample_size,
        "n_observations": int(len(data)),
        "n_jobs": 1,
        "metric": metric,
        "feature_level": feature_level,
    }
    if feature_level == "derived":
        metadata["rollup"] = bool(rollup)

    return SensitivityResult(
        method="pfi",
        perturb=perturb,
        scores=scores_df,
        curves=None,
        metadata=metadata,
    )


class _TargetRngs:
    """
    One generator per reported target.

    Each target gets its own ``SeedSequence`` child keyed by its name, so a
    target's permutations do not change when other targets are added,
    removed, reordered or regrouped (``groups=``, ``variables=``).
    """

    def __init__(self, random_state: Optional[int]):
        self._entropy = np.random.SeedSequence(random_state).entropy

    def for_target(self, name: str) -> np.random.Generator:
        key = int.from_bytes(hashlib.blake2b(str(name).encode(), digest_size=8).digest(), "big")
        return np.random.default_rng(np.random.SeedSequence(self._entropy, spawn_key=(key,)))


# ---------------------------------------------------------------------- #
# Strategy: survival (concordance index)                                 #
# ---------------------------------------------------------------------- #


def _survival_columns(fit: Any):
    """``(time_col, event_col)`` when ``fit`` is a lifelines survival fit, else None."""
    blueprint = getattr(getattr(fit, "fit", fit), "blueprint", None)
    if isinstance(blueprint, dict) and blueprint.get("event_col"):
        return blueprint.get("time_col") or blueprint.get("outcome_name"), blueprint["event_col"]
    return None


def _run_survival(
    fit: Any,
    data: pd.DataFrame,
    time_col: str,
    event_col: str,
    bindings: Sequence[VariableBinding],
    n_repeats: int,
    random_state: int,
    metric: Optional[str],
) -> pd.DataFrame:
    """Permutation importance for a survival model, scored by Harrell's C-index.

    The score is the concordance between the predicted expected survival time
    (``.pred``) and the observed (time, event) pairs, so higher is better and
    importance is ``baseline C - permuted C``. Predictors are permuted on the raw
    evaluation frame and the fit predicts from it, so a recipe (if any) re-bakes.
    """
    from lifelines.utils import concordance_index

    if metric not in (None, "concordance"):
        raise SensitivityError(
            f"Unsupported metric {metric!r} for a survival model. PFI scores "
            "survival_reg by concordance index; pass metric=None or 'concordance'."
        )
    missing = [c for c in (time_col, event_col) if c not in data.columns]
    if missing:
        raise SensitivityError(
            f"Survival PFI needs the time and event columns in `data`; missing {missing}."
        )

    needed = [time_col, event_col] + [b.primary_column or b.name for b in bindings]
    frame = data.dropna(subset=list(dict.fromkeys(needed))).reset_index(drop=True)
    if len(frame) < 2:
        raise SensitivityError("Survival PFI needs at least two complete rows.")
    times = frame[time_col].to_numpy(dtype=float)
    events = frame[event_col].to_numpy()

    def cindex(df: pd.DataFrame) -> float:
        pred = fit.predict(df)[".pred"].to_numpy(dtype=float)
        return float(concordance_index(times, pred, events))

    baseline = cindex(frame)
    rng = np.random.default_rng(random_state)
    lbl = _model_label(fit)
    rows = []
    for binding in bindings:
        name = binding.name
        cols = [binding.primary_column or binding.name]
        deltas = []
        for _ in range(n_repeats):
            perm_idx = rng.permutation(len(frame))
            perturbed = frame.copy()
            for col in cols:
                perturbed[col] = frame[col].to_numpy()[perm_idx]
            deltas.append(baseline - cindex(perturbed))
        rows.append(
            {
                "feature": name,
                "baked_feature": ",".join(cols),
                "importance": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
                "n_samples_used": int(len(frame)),
                "model": lbl,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- #
# Strategy: baked                                                        #
# ---------------------------------------------------------------------- #


def _run_baked(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    n_repeats: int,
    random_state: Optional[int],
    n_jobs: int,
    metric: Optional[str],
    groups: Optional[Dict[str, Sequence[str]]] = None,
    feature_level: str = "original",
    rollup: bool = True,
) -> pd.DataFrame:
    """
    Grouped permutation importance on baked feature columns.

    Rather than call ``sklearn.inspection.permutation_importance`` per
    baked column and then sum the per-column importances into a
    user-facing binding (which biases downward when descendants are
    correlated — the typical case for lag/rolling families), we permute
    all descendants of a binding **jointly** using the same row
    permutation. The group permutation preserves within-group
    correlations (row 3's ``sales_lag_1`` still matches row 3's
    ``sales_lag_7``) so the measured score drop reflects the collective
    importance of the variable family rather than an underestimated sum.
    For a binding with a single descendant this is exactly sklearn's
    per-column permutation.

    The ``n_jobs`` parameter is accepted for signature compatibility with
    the dispatcher; grouped permutation is computed inline.
    """
    from sklearn.metrics import get_scorer

    estimator = _extract_estimator(fit)

    # Route through the shared helper so recipe row-drops (step_naomit
    # after step_lag, etc.) don't produce a length mismatch between X
    # and y.
    X, y, _valid_mask = build_feature_matrix(fit, bridge, data, target)
    if y is None:
        raise SensitivityError(
            f"Target column {target!r} not found in baked or raw data; " f"cannot compute PFI."
        )

    if metric is None:

        def scorer(est, _X, _y):
            # adapted_score computes R^2 via predictions, so it works for both
            # sklearn estimators (which have .score) and statsmodels results
            # objects (which do not).
            return adapted_score(est, _X, _y)

    else:
        sk_scorer = get_scorer(metric)

        def scorer(est, _X, _y):
            return sk_scorer(est, _X, _y)

    try:
        baseline_score = scorer(estimator, X, y)
    except Exception as exc:
        raise SensitivityError(
            f"PFI baseline score failed: {exc}. Verify the estimator was "
            f"fitted on the same feature columns as the baked data."
        ) from exc

    rngs = _TargetRngs(random_state)
    lbl = _model_label(fit)

    if feature_level == "derived":
        return _derived_rows(
            bridge=bridge,
            estimator=estimator,
            scorer=scorer,
            baseline_score=baseline_score,
            X=X,
            y=y,
            bindings=bindings,
            n_repeats=n_repeats,
            rngs=rngs,
            rollup=rollup,
            label=lbl,
        )

    # Original level on a row-wise recipe: permute the raw column and
    # re-bake (R important's "original" mode). Requires that baking keeps
    # every row so permuted and baseline matrices stay aligned.
    raw_rebake = (
        bridge.has_recipe
        and bridge.required_history() == 0
        and not bridge.is_raw_path()
        and len(X) == len(data)
    )
    seed_names = set(bridge._compute_bindings().keys())

    # The raw re-bake aligns permuted rows to the baseline by index label, so
    # it works on a copy with a unique RangeIndex: a caller frame with a
    # duplicated index (concatenated panels) would otherwise be refused. The
    # reference mask comes from baking that same copy; the baseline outcome
    # ``y`` still guards the alignment.
    rebake_data = data
    rebake_ref_mask = _valid_mask
    if raw_rebake:
        rebake_data = data.reset_index(drop=True)
        _, _, rebake_ref_mask = build_feature_matrix(fit, bridge, rebake_data, target)

    rows = []
    for feature_name, descendants in _importance_targets(bindings, groups, list(X.columns)):
        rng = rngs.for_target(feature_name)
        raw_members = _raw_members(feature_name, bindings, groups, seed_names, data)
        if raw_rebake and raw_members:
            deltas = []
            for _ in range(n_repeats):
                perm_idx = rng.permutation(len(data))
                perturbed = rebake_data.copy()
                for col in raw_members:
                    perturbed[col] = rebake_data[col].to_numpy()[perm_idx]
                X_perm, y_perm, _mask = build_feature_matrix(fit, bridge, perturbed, target)
                X_perm = _align_rebaked(X_perm, y_perm, _mask, y, rebake_ref_mask, feature_name)
                try:
                    permuted_score = scorer(estimator, X_perm, y)
                except Exception as exc:
                    raise SensitivityError(
                        f"PFI permuted score failed for {feature_name!r}: {exc}"
                    ) from exc
                deltas.append(baseline_score - permuted_score)
            rows.append(
                {
                    "feature": feature_name,
                    "baked_feature": ",".join(descendants) or feature_name,
                    "importance": float(np.mean(deltas)),
                    "importance_std": float(np.std(deltas)),
                    "n_samples_used": int(len(X)),
                    "model": lbl,
                }
            )
            continue

        if not descendants:
            rows.append(
                {
                    "feature": feature_name,
                    "baked_feature": feature_name,
                    "importance": 0.0,
                    "importance_std": 0.0,
                    "n_samples_used": int(len(X)),
                    "model": lbl,
                }
            )
            continue

        deltas = []
        X_values = {c: X[c].to_numpy().copy() for c in descendants}
        for _ in range(n_repeats):
            perm_idx = rng.permutation(len(X))
            X_perm = X.copy()
            for col in descendants:
                X_perm[col] = X_values[col][perm_idx]
            try:
                permuted_score = scorer(estimator, X_perm, y)
            except Exception as exc:
                raise SensitivityError(
                    f"PFI permuted score failed for {feature_name!r}: {exc}"
                ) from exc
            deltas.append(baseline_score - permuted_score)

        rows.append(
            {
                "feature": feature_name,
                "baked_feature": ",".join(descendants),
                "importance": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
                "n_samples_used": int(len(X)),
                "model": lbl,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------- #
# Strategy: raw                                                          #
# ---------------------------------------------------------------------- #


def _run_raw(
    fit: Any,
    bridge: PreprocessBridge,
    data: pd.DataFrame,
    target: str,
    bindings: List[VariableBinding],
    n_repeats: int,
    random_state: Optional[int],
    metric: Optional[str],
    groups: Optional[Dict[str, Sequence[str]]] = None,
) -> pd.DataFrame:
    """
    Permute raw input columns and re-bake before each prediction.

    For each binding, we measure the metric drop relative to the unshuffled
    baseline, averaged over ``n_repeats`` permutations.
    """
    from sklearn.metrics import r2_score, mean_squared_error

    rngs = _TargetRngs(random_state)
    targets = _raw_importance_targets(bindings, groups, data)
    _check_raw_permutable(targets, bindings, groups, bridge, data)

    # Both scorers follow "higher is better" semantics (r2 directly,
    # neg_mse by negation), so importance = baseline_score - permuted_score
    # is meaningful for any supported metric.
    outcome_numeric = pd.api.types.is_numeric_dtype(data[target])
    if metric is None and not outcome_numeric:
        # Class labels: accuracy is the higher-is-better default.
        from sklearn.metrics import accuracy_score

        scorer = accuracy_score
    elif metric is None or metric == "r2":
        scorer = r2_score
    elif metric == "neg_mean_squared_error":
        scorer = lambda yt, yp: -mean_squared_error(yt, yp)  # noqa: E731
    elif metric == "neg_root_mean_squared_error":
        scorer = lambda yt, yp: -np.sqrt(mean_squared_error(yt, yp))  # noqa: E731
    else:
        raise SensitivityError(
            f"Unsupported metric for perturb='raw' PFI: {metric!r}. "
            f"Use 'r2', 'neg_mean_squared_error' or 'neg_root_mean_squared_error' "
            f"(aliases: {sorted(_METRIC_ALIASES)})."
        )

    # Lag steps at the start of a series leave NaN targets. Filter them up
    # front so r2_score doesn't return NaN for every permuted score.
    valid_target_mask = ~data[target].isna().to_numpy()
    y_truth = data[target].values[valid_target_mask]

    baseline_pred = _predict(fit, bridge, data)
    baseline_pred = np.asarray(baseline_pred)
    if len(baseline_pred) != len(data):
        # Recipe dropped rows during predict (e.g. step_naomit); align to the
        # truth vector as best we can by taking the last len(baseline_pred)
        # rows of the valid mask.
        valid_target_mask = valid_target_mask[-len(baseline_pred) :]
        y_truth = data[target].values[-len(baseline_pred) :][valid_target_mask]
    baseline_pred_valid = baseline_pred[valid_target_mask]
    baseline_score = scorer(y_truth, baseline_pred_valid)

    rows = []
    for feature_name, members in targets:
        binding = _binding_named(bindings, feature_name)
        # If the binding is purely deterministic, raw permutation is meaningless.
        # Grouped targets are user columns, so they are shuffled even when a
        # same-named binding would have been calendar-only.
        if binding is not None and binding.is_deterministic and not groups:
            rows.append(
                {
                    "feature": feature_name,
                    "baked_feature": feature_name,
                    "importance": 0.0,
                    "importance_std": 0.0,
                    "n_samples_used": int(len(data)),
                }
            )
            continue

        rng = rngs.for_target(feature_name)
        deltas = []
        for _ in range(n_repeats):
            perturbed = data.copy()
            if groups:
                # One index for every member so within-group rows stay paired.
                perm_idx = rng.permutation(len(perturbed))
                for col in members:
                    values = perturbed[col].to_numpy().copy()
                    perturbed[col] = values[perm_idx]
            else:
                col = members[0]
                shuffled = perturbed[col].sample(
                    frac=1.0, random_state=int(rng.integers(0, 2**31 - 1))
                )
                shuffled.index = perturbed.index
                perturbed[col] = shuffled
            pred = np.asarray(_predict(fit, bridge, perturbed))
            if len(pred) != len(valid_target_mask):
                # Same alignment shim as the baseline path above.
                pred_valid = pred[-len(valid_target_mask) :][valid_target_mask]
            else:
                pred_valid = pred[valid_target_mask]
            score = scorer(y_truth, pred_valid)
            deltas.append(baseline_score - score)

        rows.append(
            {
                "feature": feature_name,
                "baked_feature": ",".join(members),
                "importance": float(np.mean(deltas)),
                "importance_std": float(np.std(deltas)),
                "n_samples_used": int(len(data)),
            }
        )

    df = pd.DataFrame(rows)
    df["model"] = _model_label(fit)
    return df


# ---------------------------------------------------------------------- #
# Helpers                                                                #
# ---------------------------------------------------------------------- #


# Short names accepted by both strategies, mapped to the sklearn scorer
# name. Every target is "higher is better", so importance = baseline -
# permuted stays positive for a helpful variable.
_METRIC_ALIASES = {
    "r_squared": "r2",
    "rsq": "r2",
    "mse": "neg_mean_squared_error",
    "neg_mse": "neg_mean_squared_error",
    "rmse": "neg_root_mean_squared_error",
    "neg_rmse": "neg_root_mean_squared_error",
}


def _canonical_metric(metric: Optional[str]) -> Optional[str]:
    """Map a short metric name to its sklearn scorer name."""
    if metric is None:
        return None
    return _METRIC_ALIASES.get(metric, metric)


def _align_rebaked(
    X_perm: pd.DataFrame,
    y_perm: Optional[np.ndarray],
    perm_mask: pd.Series,
    y: np.ndarray,
    base_mask: pd.Series,
    feature_name: str,
) -> pd.DataFrame:
    """Reorder a re-baked permuted matrix onto the baseline rows, or raise.

    A row count check alone is not enough: a recipe step can drop or reorder
    rows depending on the permuted values (``step_naomit`` on a derived
    column, ``step_arrange`` on the permuted column). Rows are matched by the
    baked frame's index labels (which ``build_feature_matrix`` reports through
    its ``valid_mask``); when the outcome survives baking, the realigned
    outcome must equal the baseline outcome exactly, which also catches a
    step that resets the index after reordering.
    """
    base_labels = base_mask.index[base_mask.to_numpy()]
    perm_labels = perm_mask.index[perm_mask.to_numpy()]
    if len(perm_labels) != len(base_labels):
        raise SensitivityError(
            f"PFI: re-baking after permuting {feature_name!r} changed "
            f"the row count ({len(perm_labels)} vs {len(base_labels)})."
        )
    if (
        not (base_labels.is_unique and perm_labels.is_unique)
        or not base_labels.isin(perm_labels).all()
    ):
        raise SensitivityError(
            f"PFI: re-baking after permuting {feature_name!r} kept a different "
            "set of rows than the baseline bake, so permuted predictions cannot "
            "be aligned with the outcome. Use feature_level='derived'."
        )
    order = pd.Index(perm_labels).get_indexer(base_labels)
    X_aligned = X_perm.iloc[order].reset_index(drop=True)
    if y_perm is not None:
        y_aligned = np.asarray(y_perm)[order]
        same = (y_aligned == np.asarray(y)) | (pd.isna(y_aligned) & pd.isna(np.asarray(y)))
        if not bool(np.all(same)):
            raise SensitivityError(
                f"PFI: re-baking after permuting {feature_name!r} reordered or "
                "replaced rows (the baked outcome no longer lines up with the "
                "baseline), so permuted predictions cannot be aligned with the "
                "outcome. Use feature_level='derived'."
            )
    return X_aligned


def _raw_members(
    feature_name: str,
    bindings: List[VariableBinding],
    groups: Optional[Dict[str, Sequence[str]]],
    seed_names: set,
    data: pd.DataFrame,
) -> List[str]:
    """
    Raw columns to shuffle for an original-level target, or ``[]`` when the
    target is not made of original predictors present in ``data`` (a baked
    column named directly, a deterministic binding) and must use the joint
    baked-column permutation instead.
    """
    if groups and feature_name in groups:
        members = []
        for member in groups[feature_name]:
            binding = _binding_named(bindings, member)
            column = binding.primary_column if binding is not None else member
            if column not in seed_names or column not in data.columns:
                return []
            if column not in members:
                members.append(column)
        return members
    binding = _binding_named(bindings, feature_name)
    if binding is None or binding.is_deterministic:
        return []
    column = binding.primary_column
    if column not in seed_names or column not in data.columns:
        return []
    return [column]


def _derived_rows(
    bridge: PreprocessBridge,
    estimator: Any,
    scorer: Any,
    baseline_score: float,
    X: pd.DataFrame,
    y: np.ndarray,
    bindings: List[VariableBinding],
    n_repeats: int,
    rngs: "_TargetRngs",
    rollup: bool,
    label: str,
) -> pd.DataFrame:
    """
    Derived-level PFI: permute each baked model column on its own, then
    (optionally) sum the drops into the parent predictor(s) from the prepped
    recipe's derived-to-parent map.
    """
    wanted = set()
    for binding in bindings:
        wanted.update(binding.baked_columns)
    columns = [c for c in X.columns if c in wanted]
    parent_map = bridge.derived_parent_map()

    per_column: Dict[str, np.ndarray] = {}
    for col in columns:
        values = X[col].to_numpy().copy()
        rng = rngs.for_target(col)
        deltas = []
        for _ in range(n_repeats):
            perm_idx = rng.permutation(len(X))
            X_perm = X.copy()
            X_perm[col] = values[perm_idx]
            try:
                permuted_score = scorer(estimator, X_perm, y)
            except Exception as exc:
                raise SensitivityError(f"PFI permuted score failed for {col!r}: {exc}") from exc
            deltas.append(baseline_score - permuted_score)
        per_column[col] = np.asarray(deltas, dtype=float)

    def _parents(col: str) -> tuple:
        return parent_map.get(col) or (col,)

    if not rollup:
        return pd.DataFrame(
            [
                {
                    "feature": col,
                    "baked_feature": col,
                    "parent": ",".join(_parents(col)),
                    "importance": float(np.mean(per_column[col])),
                    "importance_std": float(np.std(per_column[col])),
                    "n_samples_used": int(len(X)),
                    "model": label,
                }
                for col in columns
            ]
        )

    # Roll up in binding order; a column with several parents (an
    # interaction) counts toward each of them.
    binding_names = {b.name for b in bindings}
    order: List[str] = []
    members: Dict[str, List[str]] = {}
    for binding in bindings:
        for col in columns:
            if col not in binding.baked_columns:
                continue
            keys = [p for p in _parents(col) if p in binding_names] or [binding.name]
            for key in keys:
                if key not in members:
                    members[key] = []
                    order.append(key)
                if col not in members[key]:
                    members[key].append(col)

    rows = []
    for parent in order:
        cols = members[parent]
        summed = np.sum([per_column[c] for c in cols], axis=0)
        rows.append(
            {
                "feature": parent,
                "baked_feature": ",".join(cols),
                "importance": float(np.mean(summed)),
                "importance_std": float(np.std(summed)),
                "n_samples_used": int(len(X)),
                "model": label,
            }
        )
    return pd.DataFrame(rows)


def _binding_named(bindings: List[VariableBinding], name: str) -> Optional[VariableBinding]:
    for binding in bindings:
        if binding.name == name:
            return binding
    return None


def _columns_for_member(
    bindings: List[VariableBinding], member: str, columns: Sequence[str]
) -> List[str]:
    """Baked columns for one raw name that are present in ``columns``."""
    present = set(columns)
    binding = _binding_named(bindings, member)
    if binding is not None:
        found = [col for col in binding.baked_columns if col in present]
        if found:
            return found
    if member in present:
        return [member]
    return []


def _importance_targets(
    bindings: List[VariableBinding],
    groups: Optional[Dict[str, Sequence[str]]],
    columns: Sequence[str],
) -> List[tuple]:
    """
    ``(reported name, baked columns to permute together)``.

    With ``groups=None`` this is one target per binding, which is the
    historical family rollup. With groups, each named group is one target
    and its members are not also reported on their own.
    """
    if not groups:
        present = set(columns)
        return [
            (binding.name, [col for col in binding.baked_columns if col in present])
            for binding in bindings
        ]

    claimed = set()
    used_columns = set()
    targets = []
    for group_name, members in groups.items():
        descendants: List[str] = []
        for member in members:
            found = _columns_for_member(bindings, member, columns)
            if not found:
                raise SensitivityError(
                    "group %r member %r matches no baked or raw column" % (group_name, member)
                )
            binding = _binding_named(bindings, member)
            if binding is not None:
                claimed.add(binding.name)
            claimed.add(member)
            for col in found:
                if col not in used_columns:
                    descendants.append(col)
                    used_columns.add(col)
        targets.append((group_name, descendants))

    present = set(columns)
    for binding in bindings:
        if binding.name in claimed:
            continue
        if any(col in used_columns for col in binding.baked_columns):
            continue
        targets.append((binding.name, [col for col in binding.baked_columns if col in present]))
    return targets


def _check_raw_permutable(
    targets: List[tuple],
    bindings: List[VariableBinding],
    groups: Optional[Dict[str, Sequence[str]]],
    bridge: PreprocessBridge,
    data: pd.DataFrame,
) -> None:
    """
    Refuse raw-mode targets that have no column to shuffle in ``data``.

    ``perturb='raw'`` shuffles a column of the evaluation frame and re-bakes.
    A recipe-derived column (``price_lag_1``) exists only after baking, so
    there is nothing to shuffle; it used to come back as a NaN importance.
    Deterministic bindings are skipped: they are reported as 0 without a
    shuffle.
    """
    unavailable = []
    for feature_name, members in targets:
        binding = _binding_named(bindings, feature_name)
        if binding is not None and binding.is_deterministic and not groups:
            continue
        if not members or any(col not in data.columns for col in members):
            unavailable.append(feature_name)
    if not unavailable:
        return

    parents = sorted(
        name
        for name, binding in bridge._compute_bindings().items()
        if name in data.columns and any(col in binding.baked_columns for col in unavailable)
    )
    parent_hint = f", or name the raw column(s) they are derived from: {parents}" if parents else ""
    raise SensitivityError(
        f"perturb='raw' cannot permute {unavailable}: they are not columns of the "
        f"evaluation data (recipe-derived columns exist only after baking). "
        f"Use perturb='baked' to permute the baked column(s) directly{parent_hint}."
    )


def _raw_importance_targets(
    bindings: List[VariableBinding],
    groups: Optional[Dict[str, Sequence[str]]],
    data: pd.DataFrame,
) -> List[tuple]:
    """``(reported name, raw columns to shuffle together)``."""
    if not groups:
        return [(binding.name, [binding.primary_column]) for binding in bindings]

    claimed = set()
    used_columns = set()
    targets = []
    for group_name, members in groups.items():
        columns: List[str] = []
        for member in members:
            binding = _binding_named(bindings, member)
            if binding is not None and binding.primary_column in data.columns:
                column = binding.primary_column
                claimed.add(binding.name)
            elif member in data.columns:
                column = member
            else:
                raise SensitivityError(
                    "group %r member %r matches no raw column" % (group_name, member)
                )
            if column not in columns:
                columns.append(column)
            used_columns.add(column)
        targets.append((group_name, columns))

    for binding in bindings:
        if binding.name in claimed or binding.primary_column in used_columns:
            continue
        targets.append((binding.name, [binding.primary_column]))
    return targets


# Local aliases forward to py_sensitivity.engines._common so the PFI module
# continues to work but doesn't duplicate shared helpers.
_extract_estimator = extract_estimator
_estimator_feature_columns = estimator_feature_columns
