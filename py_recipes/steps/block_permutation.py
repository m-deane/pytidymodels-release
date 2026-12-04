"""
Block permutation importance feature selection for py-recipes.

StepSelectBlockPermutation is a time-series-aware variant of permutation
importance that shuffles contiguous *blocks* of rows rather than individual
rows, preserving short-range autocorrelation while breaking the predictive
signal between feature(s) and target.

Two fixes are implemented here beyond the naive block-shuffle:

Joint-shuffle invariant (Ch. 4 §4.4)
--------------------------------------
When ``feature_groups`` is supplied, all columns in a group are permuted with
*one* shared index vector per (repeat, group).  Permuting columns of a group
independently destroys within-group cross-correlation, conflating two distinct
effects and biasing group importance upward.

Stationary bootstrap (Ch. 4 §4.2–4.3)
----------------------------------------
When ``block_size="auto"`` the Politis-White (2004) / Patton et al. (2009)
automatic block-length selector is used (``arch.bootstrap.optimal_block_length``).
For grouped features the selector runs column-wise and the *maximum* is taken —
the slowest-mixing column in the group governs the block length.  ``arch`` is an
optional dependency; if not installed the step falls back to the fixed block_size
with a warning.

The ``_block_shuffle_column`` primitive (fixed non-overlapping blocks) is kept
for backward compatibility and for the ``block_size != "auto"`` path.  The
stationary bootstrap path uses ``arch.bootstrap.StationaryBootstrap`` directly,
which samples overlapping blocks with geometrically distributed lengths — a
superior estimator for most financial series.
"""

from __future__ import annotations

import math
import warnings
from typing import Dict, List, Literal, Optional, Tuple, Union, Any

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError

# ---------------------------------------------------------------------------
# Primitive: fixed non-overlapping block shuffle
# ---------------------------------------------------------------------------


def _block_shuffle_column(
    values: np.ndarray,
    block_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Return a copy of *values* where contiguous non-overlapping blocks of
    ``block_size`` rows have been randomly reordered.

    Within each block the original row order is preserved.  The last block may
    contain fewer than ``block_size`` elements.
    """
    n = len(values)
    n_blocks = math.ceil(n / block_size)
    blocks: List[np.ndarray] = [
        values[b * block_size : min((b + 1) * block_size, n)] for b in range(n_blocks)
    ]
    idx = rng.permutation(n_blocks)
    return np.concatenate([blocks[i] for i in idx])


# ---------------------------------------------------------------------------
# Block-length selection helpers
# ---------------------------------------------------------------------------


def _politis_white_block_length(X_cols: np.ndarray) -> int:
    """
    Compute the Politis-White optimal mean block length for a 2-D array
    (n_rows × n_cols) and return the column-wise **maximum**.

    Requires ``arch >= 5.3``.  Falls back to a simple rule-of-thumb
    (ceil(n^(1/3))) when arch is unavailable.
    """
    try:
        from arch.bootstrap import optimal_block_length
    except ImportError:
        n = X_cols.shape[0]
        return max(1, int(np.ceil(n ** (1 / 3))))

    if X_cols.ndim == 1:
        X_cols = X_cols.reshape(-1, 1)

    results = optimal_block_length(X_cols)
    # optimal_block_length returns a DataFrame with columns 'stationary' and 'circular'
    if hasattr(results, "stationary"):
        bl = results["stationary"].values
    elif hasattr(results, "values"):
        bl = np.asarray(results.values).ravel()
    else:
        bl = np.asarray(results).ravel()

    return max(1, int(np.ceil(float(np.nanmax(bl)))))


def _stationary_bootstrap_index(
    n: int, mean_block_length: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Draw one stationary-bootstrap permutation index for a series of length *n*
    using ``arch.bootstrap.StationaryBootstrap``.

    Returns an int64 array of length *n* representing a permuted row order.
    Falls back to a simple block shuffle when arch is unavailable.
    """
    try:
        from arch.bootstrap import StationaryBootstrap

        bs = StationaryBootstrap(mean_block_length, np.arange(n))
        # bootstrap() yields ((index_array,), kw_dict); zip pairs with range to get one draw
        for (args, _kwargs), _ in zip(bs.bootstrap(1), range(1)):
            return args[0].astype(np.intp)
    except ImportError:
        pass

    # Fallback: simple block permutation index
    block_size = max(1, mean_block_length)
    n_blocks = math.ceil(n / block_size)
    blocks = [np.arange(b * block_size, min((b + 1) * block_size, n)) for b in range(n_blocks)]
    order = rng.permutation(n_blocks)
    return np.concatenate([blocks[i] for i in order]).astype(np.intp)


# ---------------------------------------------------------------------------
# Nogueira-Brown stability index (Ch. 2 §2.6)
# ---------------------------------------------------------------------------


def _nogueira_brown(Z: np.ndarray) -> Tuple[float, float, float]:
    """
    Compute the Nogueira-Brown stability index Φ̂ and its 95% CI.

    Parameters
    ----------
    Z : bool ndarray of shape (M, d)
        Binary selection matrix: Z[m, j] = 1 if feature j was selected in
        fold m.

    Returns
    -------
    phi_hat : float
    ci_lower : float  (95 % lower bound)
    ci_upper : float  (95 % upper bound)
    """
    M, d = Z.shape
    if M < 2:
        return float("nan"), float("nan"), float("nan")

    p_hat = Z.mean(axis=0)  # (d,)
    V_hat = (p_hat * (1 - p_hat) * M / (M - 1)).mean()
    D_hat = p_hat.mean() * (1 - p_hat.mean())

    if D_hat < 1e-12:
        return 1.0, 1.0, 1.0

    phi = 1.0 - V_hat / D_hat

    # Asymptotic variance (Nogueira et al. 2018, Theorem 18)
    K = Z.sum()
    kbar = K / d
    variance = (
        4.0
        / (M**2 * d**2 * D_hat**2)
        * ((d * kbar - K) ** 2 - K * (d - kbar) * (2 * kbar - d + 2 * K / d) / (M * (M - 1)))
    )
    se = float(np.sqrt(max(variance, 0.0)))
    z95 = 1.96
    return float(phi), float(phi - z95 * se), float(phi + z95 * se)


# ---------------------------------------------------------------------------
# Main step
# ---------------------------------------------------------------------------


class StepSelectBlockPermutation:
    """
    Time-series-aware feature selection via block permutation importance.

    Supports two corrections beyond the naive per-feature block shuffle:

    **Grouped PFI (joint-shuffle invariant)**
        Pass ``feature_groups`` as a ``dict[group_name, list[column_names]]``.
        All columns in a group are permuted with the *same* row-index vector per
        (repeat, group), preserving within-group cross-correlation.  Importance
        is reported at the group level; the group is kept or dropped as a unit.
        ``None`` (default) treats every column as its own singleton group.

    **Stationary bootstrap (Politis-White auto block length)**
        Set ``block_size="auto"`` (default) to use
        ``arch.bootstrap.optimal_block_length`` for automatic block-length
        selection followed by ``arch.bootstrap.StationaryBootstrap``.  For
        grouped features the maximum column-wise block length is used.  Falls
        back gracefully to fixed-block shuffle when ``arch`` is not installed.

    **Per-fold stability tracking**
        When ``cv_splitter`` is provided the step runs importance estimation on
        each fold's test set and records ``fold_importances_`` (DataFrame with
        one column per fold) and ``stability_`` (Nogueira-Brown Φ̂ + 95% CI).
        Use ``stability_report()`` for a formatted summary.

    Args:
        outcome:
            Name of the outcome (target) column.
        feature_groups:
            ``dict[str, list[str]]`` mapping group name → list of feature column
            names.  ``None`` (default) → one singleton group per feature.
        block_size:
            ``"auto"`` (default) — Politis-White automatic selector.
            ``int`` — fixed block size (rows per block).
        n_repeats:
            Permutation repeats per (group, fold) triple (default 30).
        threshold:
            Keep group when mean importance > threshold (default 0.0).
            Ignored when ``n_features_to_select`` is set.
        n_features_to_select:
            Keep exactly this many top groups (overrides ``threshold``).
        estimator:
            sklearn-compatible estimator.  Defaults to
            ``RandomForestRegressor(n_estimators=50, random_state=42)``.
        scoring:
            Scoring metric string (default ``"neg_mean_squared_error"``).
        cv_splitter:
            Optional sklearn-compatible time-series cross-validator.  When
            supplied, importance is computed per fold and stability diagnostics
            are populated.
        random_state:
            Random seed.

    Attributes (set after ``prep()``)
    ------------------------------------
    _selected_features : list[str]
        Retained individual feature column names.
    _selected_groups : list[str]
        Retained group names.
    _importances : dict[str, float]
        Mean importance per group.
    fold_importances_ : pd.DataFrame | None
        Per-fold group importances (rows=groups, cols=fold_0…fold_k).
        Populated only when ``cv_splitter`` is supplied.
    stability_ : dict | None
        Keys: ``phi_hat``, ``ci_lower``, ``ci_upper``, ``passes_gate``.
        Populated only when ``cv_splitter`` is supplied.
    _effective_block_size : int
        Block length actually used (after auto-selection or fold scaling).

    Examples:
        # Singleton groups (backward-compatible with original step)
        >>> step = StepSelectBlockPermutation(outcome='y', n_repeats=30)
        >>> step.prep(X_train, y_train)
        >>> X_selected = step.bake(X_test)

        # Grouped PFI with auto block length
        >>> groups = {"momentum": ["mom_1m", "mom_3m", "mom_6m"],
        ...           "value": ["pe_ratio", "pb_ratio"]}
        >>> step = StepSelectBlockPermutation(
        ...     outcome='y', feature_groups=groups, block_size="auto", n_repeats=30
        ... )
        >>> step.prep(X_train, y_train)
        >>> X_selected = step.bake(X_test)

        # Via recipe
        >>> rec = recipe(data, "y ~ .").step_select_block_permutation(
        ...     outcome='y', block_size="auto", n_repeats=30
        ... )
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    def __init__(
        self,
        outcome: str,
        feature_groups: Optional[Union[Dict[str, List[str]], Literal["auto"]]] = None,
        block_size: Union[int, Literal["auto"]] = "auto",
        n_repeats: int = 30,
        threshold: float = 0.0,
        n_features_to_select: Optional[int] = None,
        fdr_method: Optional[str] = "by",
        alpha: float = 0.10,
        estimator: Optional[Any] = None,
        scoring: str = "neg_mean_squared_error",
        cv_splitter: Optional[Any] = None,
        random_state: Optional[int] = None,
    ) -> None:
        if isinstance(block_size, int) and block_size < 1:
            raise ValueError(f"block_size must be >= 1 or 'auto'; got {block_size}")
        if n_repeats < 1:
            raise ValueError(f"n_repeats must be >= 1; got {n_repeats}")
        if n_features_to_select is not None and n_features_to_select < 1:
            raise ValueError(f"n_features_to_select must be >= 1; got {n_features_to_select}")
        if feature_groups is not None and feature_groups != "auto":
            if not isinstance(feature_groups, dict):
                raise ValueError(
                    "feature_groups must be a dict, 'auto', or None; "
                    f"got {type(feature_groups).__name__}"
                )
        if fdr_method is not None and fdr_method not in ("bh", "by"):
            raise ValueError(f"fdr_method must be None, 'bh', or 'by'; got {fdr_method!r}")
        if not (0.0 < alpha <= 1.0):
            raise ValueError(f"alpha must be in (0, 1]; got {alpha}")

        self.outcome = outcome
        self.feature_groups = feature_groups
        self.block_size = block_size
        self.n_repeats = n_repeats
        self.threshold = threshold
        self.n_features_to_select = n_features_to_select
        self.fdr_method = fdr_method
        self.alpha = alpha
        self.estimator = estimator
        self.scoring = scoring
        self.cv_splitter = cv_splitter
        self.random_state = random_state

        # Set after prep()
        self._selected_features: Optional[List[str]] = None
        self._selected_groups: Optional[List[str]] = None
        self._importances: Optional[Dict[str, float]] = None
        self.fold_importances_: Optional[pd.DataFrame] = None
        self.stability_: Optional[Dict] = None
        self._is_fitted: bool = False
        self._effective_block_size: int = block_size if isinstance(block_size, int) else 10
        self._resolved_groups: Optional[Dict[str, List[str]]] = None
        self._pvalues: Optional[Dict[str, float]] = None

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_estimator(self) -> Any:
        if self.estimator is not None:
            return self.estimator
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=50, random_state=42)

    def _build_scorer(self, estimator: Any):
        try:
            from sklearn.metrics import get_scorer

            return get_scorer(self.scoring)
        except Exception:

            def _neg_mse(est, X, y):
                preds = est.predict(X)
                return -float(np.mean((np.asarray(y) - np.asarray(preds)) ** 2))

            return _neg_mse

    def _resolve_groups(self, feature_cols: List[str]) -> Dict[str, List[str]]:
        """Return group dict, filling in singletons for ungrouped columns."""
        if self.feature_groups is None:
            return {col: [col] for col in feature_cols}

        if self.feature_groups == "auto":
            # Caller must resolve "auto" before calling this method
            return {col: [col] for col in feature_cols}

        # Only keep columns that exist in the data
        resolved: Dict[str, List[str]] = {}
        for gname, gcols in self.feature_groups.items():
            present = [c for c in gcols if c in feature_cols]
            if present:
                resolved[gname] = present
        # Add singletons for any column not covered by a group
        grouped_cols = {c for cols in resolved.values() for c in cols}
        for col in feature_cols:
            if col not in grouped_cols:
                resolved[col] = [col]
        return resolved

    def _build_auto_groups(self, X: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Build feature groups from fold-local Spearman correlation.
        Uses agglomerative clustering on 1 - |ρ|, average linkage, cut at distance 0.3
        (equivalent to max within-cluster |ρ| >= 0.7).
        """
        import scipy.cluster.hierarchy as sch
        from scipy.spatial.distance import squareform

        corr = X.corr(method="spearman").abs()
        # Clamp to [0, 1] to guard against floating-point noise
        corr_vals = np.clip(corr.values, 0.0, 1.0)
        dist = squareform(1.0 - corr_vals, checks=False)
        linkage = sch.linkage(dist, method="average")
        labels = sch.fcluster(linkage, t=0.3, criterion="distance")
        groups: Dict[str, List[str]] = {}
        for cl_id in np.unique(labels):
            members = [c for c, l in zip(X.columns.tolist(), labels) if l == cl_id]
            groups[f"auto_cluster_{cl_id}"] = members
        return groups

    def _auto_block_length(self, X_feat: pd.DataFrame, group_cols: List[str]) -> int:
        """Compute optimal block length for a group of columns."""
        if isinstance(self.block_size, int):
            return self.block_size

        data = X_feat[group_cols].values if len(group_cols) > 1 else X_feat[group_cols[0]].values
        try:
            bl = _politis_white_block_length(np.atleast_2d(data).T if data.ndim == 1 else data)
        except Exception as exc:
            warnings.warn(
                f"StepSelectBlockPermutation: block-length auto-selection failed "
                f"({exc}); falling back to block_size=10.",
                UserWarning,
                stacklevel=3,
            )
            bl = 10
        return max(1, bl)

    def _permute_group(
        self,
        X_feat: pd.DataFrame,
        group_cols: List[str],
        block_length: int,
        rng: np.random.Generator,
    ) -> pd.DataFrame:
        """Return a copy of X_feat with group_cols jointly permuted."""
        X_perm = X_feat.copy()
        n = len(X_feat)
        # Draw ONE index vector for the entire group (joint-shuffle invariant)
        if self.block_size == "auto":
            idx = _stationary_bootstrap_index(n, block_length, rng)
        else:
            idx = np.concatenate(
                [
                    np.arange(b * block_length, min((b + 1) * block_length, n))
                    for b in rng.permutation(math.ceil(n / block_length))
                ]
            ).astype(np.intp)

        for col in group_cols:
            X_perm[col] = X_feat[col].values[idx]
        return X_perm

    def _compute_group_importances(
        self,
        estimator: Any,
        scorer,
        X_feat: pd.DataFrame,
        y: pd.Series,
        groups: Dict[str, List[str]],
        rng: np.random.Generator,
    ) -> Tuple[Dict[str, float], Dict[str, List[float]]]:
        """
        Compute mean importance for each group on a fitted estimator.
        Returns (mean_importance_dict, null_distributions_dict).
        null_distributions_dict[group_name] is the list of per-repeat
        importance scores forming the null distribution.
        """
        baseline = float(scorer(estimator, X_feat, y))
        group_scores: Dict[str, List[float]] = {g: [] for g in groups}

        for rep in range(self.n_repeats):
            for gname, gcols in groups.items():
                bl = self._auto_block_length(X_feat, gcols)
                X_perm = self._permute_group(X_feat, gcols, bl, rng)
                perm_score = float(scorer(estimator, X_perm, y))
                group_scores[gname].append(baseline - perm_score)

        mean_imp = {g: float(np.mean(scores)) for g, scores in group_scores.items()}
        return mean_imp, group_scores

    def _select_groups(
        self,
        group_names: List[str],
        mean_imps: np.ndarray,
    ) -> List[str]:
        """Apply threshold / n_features_to_select; always keep at least 1."""
        if self.n_features_to_select is not None:
            k = max(1, min(int(self.n_features_to_select), len(group_names)))
            top = np.argsort(mean_imps)[::-1][:k]
            return [group_names[i] for i in top]

        selected = [g for g, s in zip(group_names, mean_imps) if s > self.threshold]
        if not selected:
            best = int(np.argmax(mean_imps))
            selected = [group_names[best]]
            warnings.warn(
                "StepSelectBlockPermutation: no groups exceeded "
                f"threshold={self.threshold}. Keeping the single best "
                f"group ({group_names[best]!r}) to avoid an empty DataFrame.",
                UserWarning,
                stacklevel=3,
            )
        return selected

    def _run_single_fold(
        self,
        estimator: Any,
        X_tr: pd.DataFrame,
        y_tr: pd.Series,
        X_te: pd.DataFrame,
        y_te: pd.Series,
        groups: Dict[str, List[str]],
        fold_seed: int,
    ) -> Dict[str, float]:
        """Fit estimator on the training fold and compute group importances on the
        held-out test fold (out-of-sample).

        Both folds are slices of the outer training split, so this never touches
        outer-test data; scoring on ``X_te`` is what makes the per-fold importance
        out-of-sample rather than in-sample.
        Returns only mean importances (null distributions discarded for fold path)."""
        from sklearn.base import clone

        est = clone(estimator)
        est.fit(X_tr.values, y_tr.values)
        scorer = self._build_scorer(est)
        rng = np.random.default_rng(fold_seed)
        mean_imp, _null_dists = self._compute_group_importances(
            est, scorer, X_te, y_te, groups, rng
        )
        return mean_imp

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectBlockPermutation":
        """
        Fit the step: compute block permutation importances and select features.
        """
        if not training:
            return self

        if self.outcome not in data.columns:
            raise ValueError(f"Outcome '{self.outcome}' not found in data")

        X = data
        y = data[self.outcome]

        from sklearn.base import clone

        # --- Build feature matrix ---
        feature_cols = [c for c in X.columns if c != self.outcome]
        feature_cols = [c for c in feature_cols if not pd.api.types.is_datetime64_any_dtype(X[c])]
        feature_cols = X[feature_cols].select_dtypes(include=[np.number]).columns.tolist()

        if not feature_cols:
            raise ValueError("StepSelectBlockPermutation: no numeric predictor columns found.")

        X_feat = X[feature_cols].reset_index(drop=True)
        y_arr = y.reset_index(drop=True) if hasattr(y, "reset_index") else pd.Series(y)

        # --- Resolve "auto" groups — fold-local Spearman clustering ---
        if self.feature_groups == "auto":
            resolved_groups = self._build_auto_groups(X_feat)
        else:
            resolved_groups = self._resolve_groups(feature_cols)

        self._resolved_groups = resolved_groups
        groups = resolved_groups
        group_names = list(groups.keys())

        estimator = self._get_estimator()
        seed = self.random_state if self.random_state is not None else 0

        # --- Fold-context block_size scaling (backward compat with fold loops) ---
        fold_ctx = X.attrs.get("_fold_context")
        if (
            isinstance(self.block_size, int)
            and fold_ctx is not None
            and getattr(fold_ctx, "train_indices", None) is not None
            and len(X) > 0
        ):
            scale = len(fold_ctx.train_indices) / len(X)
            if scale < 1.0:
                self._effective_block_size = max(1, round(self.block_size * scale))

        # --- CV splitter path: per-fold importances ---
        null_distributions: Optional[Dict[str, List[float]]] = None
        if self.cv_splitter is not None:
            fold_imps: List[Dict[str, float]] = []
            for fold_idx, (tr_idx, te_idx) in enumerate(self.cv_splitter.split(X_feat, y_arr)):
                X_tr = X_feat.iloc[tr_idx]
                y_tr = y_arr.iloc[tr_idx]
                X_te = X_feat.iloc[te_idx]
                y_te = y_arr.iloc[te_idx]
                if len(X_te) == 0:
                    continue
                imp = self._run_single_fold(
                    estimator, X_tr, y_tr, X_te, y_te, groups, seed + fold_idx
                )
                fold_imps.append(imp)

            if not fold_imps:
                raise ValueError(
                    "StepSelectBlockPermutation: cv_splitter produced no usable folds "
                    "(every test fold was empty). Check the splitter configuration."
                )

            # Aggregate: mean over folds
            mean_imp = {g: float(np.mean([fi[g] for fi in fold_imps])) for g in group_names}
            self.fold_importances_ = pd.DataFrame(fold_imps).T
            self.fold_importances_.columns = [f"fold_{i}" for i in range(len(fold_imps))]

            # Nogueira-Brown stability
            threshold = self.threshold
            Z = np.array(
                [[1 if fi[g] > threshold else 0 for g in group_names] for fi in fold_imps],
                dtype=float,
            )
            phi, ci_lo, ci_hi = _nogueira_brown(Z)
            self.stability_ = {
                "phi_hat": phi,
                "ci_lower": ci_lo,
                "ci_upper": ci_hi,
                "passes_gate": (phi > 0.75 and ci_lo > 0.5),
            }

        else:
            # Single-pass on full training data
            est = clone(estimator)
            est.fit(X_feat.values, y_arr.values)
            scorer = self._build_scorer(est)
            rng = np.random.default_rng(seed)
            mean_imp, null_distributions = self._compute_group_importances(
                est, scorer, X_feat, y_arr, groups, rng
            )

            # Store effective block size from first group's auto-select
            if self.block_size == "auto" and feature_cols:
                first_gcols = list(groups.values())[0]
                self._effective_block_size = self._auto_block_length(X_feat, first_gcols)

        # --- FDR selection (single-pass path only; null distributions available) ---
        # n_features_to_select takes precedence over FDR when explicitly set.
        fdr_selected: Optional[List[str]] = None
        if (
            self.fdr_method is not None
            and null_distributions is not None
            and self.n_features_to_select is None
        ):
            # p_j = P(null importance >= observed importance)
            raw_pvals = []
            group_order = list(null_distributions.keys())
            for gname in group_order:
                null = np.array(null_distributions[gname])
                obs = mean_imp[gname]
                pval = float(np.mean(null >= obs))
                raw_pvals.append(pval)

            try:
                from statsmodels.stats.multitest import multipletests

                sm_method = "fdr_bh" if self.fdr_method == "bh" else "fdr_by"
                reject, _, _, _ = multipletests(raw_pvals, alpha=self.alpha, method=sm_method)
                fdr_selected = [g for g, r in zip(group_order, reject) if r]
                self._pvalues = dict(zip(group_order, raw_pvals))
                # Always keep at least one group
                if not fdr_selected:
                    imp_values_ord = np.array([mean_imp[g] for g in group_order])
                    best = group_order[int(np.argmax(imp_values_ord))]
                    fdr_selected = [best]
                    warnings.warn(
                        "StepSelectBlockPermutation: FDR correction rejected all groups. "
                        f"Keeping the single best group ({best!r}) to avoid an empty DataFrame.",
                        UserWarning,
                        stacklevel=2,
                    )
            except ImportError:
                warnings.warn(
                    "StepSelectBlockPermutation: statsmodels not installed; "
                    "falling back to threshold-based selection.",
                    UserWarning,
                    stacklevel=2,
                )

        # --- Select groups ---
        imp_values = np.array([mean_imp[g] for g in group_names])
        if fdr_selected is not None:
            # FDR override
            selected_groups = fdr_selected
        else:
            selected_groups = self._select_groups(group_names, imp_values)

        selected_features = [col for g in selected_groups for col in groups[g]]

        self._importances = mean_imp
        self._selected_groups = selected_groups
        self._selected_features = selected_features
        self._is_fitted = True
        return self

    def stability_report(self) -> str:
        """Return a formatted stability summary (requires cv_splitter)."""
        if self.stability_ is None:
            return "No stability data — run with cv_splitter set."
        s = self.stability_
        lines = [
            f"Nogueira-Brown Φ̂ = {s['phi_hat']:.3f}  "
            f"95% CI [{s['ci_lower']:.3f}, {s['ci_upper']:.3f}]",
            f"Gate (Φ̂>0.75, CI_lo>0.5): {'PASS' if s['passes_gate'] else 'FAIL'}",
        ]
        if self.fold_importances_ is not None:
            lines.append("\nPer-fold group importances:")
            lines.append(self.fold_importances_.to_string())
        return "\n".join(lines)

    def bake(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply feature selection to *X*."""
        if not self._is_fitted or self._selected_features is None:
            raise NotFittedError(
                "This StepSelectBlockPermutation instance has not been fitted "
                "yet.  Call prep() before bake()."
            )

        cols_to_keep = list(self._selected_features)
        if self.outcome in X.columns and self.outcome not in cols_to_keep:
            cols_to_keep.append(self.outcome)

        present = [c for c in cols_to_keep if c in X.columns]
        return X[present].copy()
