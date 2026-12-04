"""
Model-X knockoff filter for FDR-controlled feature selection.

StepSelectKnockoff wraps knockpy to apply the model-X knockoff framework
(Candès, Fan, Janson & Lv 2018). This is the only selection method that
provides a rigorous finite-sample FDR guarantee without requiring a parametric
model of the outcome distribution.  The algorithm generates knockoff copies of
each feature, computes a feature importance statistic that compares a feature
to its knockoff (Lasso coefficient difference by default), and thresholds at a
data-adaptive cutoff to control FDR at the requested level.

Requires the [knockoff] optional extra:
    pip install knockpy

References
----------
Candès E, Fan Y, Janson L, Lv J (2018) "Panning for gold: 'model-X' knockoffs
for high-dimensional controlled variable selection", J. Roy. Stat. Soc. B 80(3).
"""

from __future__ import annotations

import contextlib
import warnings
from dataclasses import dataclass, field, replace
from typing import Callable, List, Optional, Union

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# numpy>=2.0 / numpy<2.0 argsort(stable=...) compatibility shim
# ---------------------------------------------------------------------------
#
# knockpy >= 1.3 calls ``np.argsort(..., stable="stable")``. The ``stable=``
# keyword was only added to ``numpy.argsort`` in NumPy 2.0. On NumPy < 2.0 the
# same intent is expressed as ``kind="stable"``. Under NumPy < 2.0 the knockpy
# call therefore raises ``TypeError: argsort() got an unexpected keyword
# argument 'stable'`` — which StepSelectKnockoff's broad ``except`` swallows,
# silently keeping ALL candidate features and destroying the FDR guarantee the
# step exists to provide.
#
# This shim wraps ``np.argsort`` for the duration of the knockpy call only,
# translating ``stable=`` to the equivalent ``kind=`` argument when running on
# NumPy < 2.0. On NumPy >= 2.0 it is a no-op (the native ``stable=`` works).

_NUMPY_HAS_STABLE_KWARG = tuple(int(p) for p in np.__version__.split(".")[:2]) >= (2, 0)


@contextlib.contextmanager
def _argsort_stable_compat():
    """Temporarily make ``np.argsort(stable=...)`` work on NumPy < 2.0.

    Translates the NumPy 2.0 ``stable=`` keyword to ``kind="stable"`` (or
    ``kind="quicksort"``) on older NumPy so third-party libraries written
    against the NumPy 2.0 API (e.g. knockpy) run unchanged. No-op on NumPy
    >= 2.0.
    """
    if _NUMPY_HAS_STABLE_KWARG:
        # Native support — nothing to patch.
        yield
        return

    _orig_argsort = np.argsort

    def _argsort_compat(a, axis=-1, kind=None, order=None, *, stable=None):
        if stable is not None:
            # stable=True -> a stable sort; stable=False -> default (quicksort)
            kind = "stable" if stable else (kind or "quicksort")
        return _orig_argsort(a, axis=axis, kind=kind, order=order)

    np.argsort = _argsort_compat
    try:
        yield
    finally:
        np.argsort = _orig_argsort


# ---------------------------------------------------------------------------
# Step class
# ---------------------------------------------------------------------------


_VALID_STATISTICS = frozenset(
    {"lasso", "lcd", "ridge", "ols", "margcorr", "lsm", "dlasso", "randomforest"}
)


@dataclass
class StepSelectKnockoff:
    """
    Model-X knockoff filter for FDR-controlled feature selection.

    Wraps ``knockpy`` (https://github.com/amspector100/knockpy) to select
    features with a rigorous finite-sample False Discovery Rate guarantee.
    Unlike model-free wrappers (Boruta, RFE, LASSO-CV), the knockoff procedure
    guarantees that the expected fraction of false discoveries among all
    selected features is at most ``fdr_level``.

    The step fits a gaussian or fixed-X knockoff sampler on the feature matrix,
    computes the signed maximum-lambda Lasso coefficient difference statistic
    (W-statistic) for each feature, then applies a data-adaptive threshold that
    controls the FDR.

    Parameters
    ----------
    outcome : str
        Name of the target column.  Required — this is a supervised step.
    fdr_level : float
        Target FDR level in (0, 1], default ``0.1`` (10 %).  Lower values are
        more conservative and select fewer features.
    ko_type : str
        Knockoff sampler type: ``'gaussian'`` (model-X Gaussian, default) or
        ``'fx'`` (fixed-X).  Gaussian knockoffs are appropriate for continuous
        feature matrices; fixed-X knockoffs are an alternative that does not
        require estimating the covariate distribution.
    statistic : str
        Knockoff feature statistic. Valid choices (passed directly to knockpy):
        ``'lasso'`` / ``'lcd'`` (default), ``'ridge'``, ``'ols'``,
        ``'margcorr'``, ``'lsm'``, ``'dlasso'``, ``'randomforest'``.
        ``'lasso'`` (cross-validated Lasso coefficient difference) is the
        recommended choice for most regression problems.
    seed : int
        Random seed.  Sets ``numpy.random.seed`` before calling knockpy for
        reproducible knockoff sampling (default ``42``).
    columns : list, str, callable, or None
        Candidate feature columns.  ``None`` (default) considers all numeric
        non-datetime columns excluding the outcome.  Pass a list of column
        names, a single column name string, or a callable that accepts a
        ``pd.DataFrame`` and returns a list of column names.
    skip : bool
        When ``True``, ``bake()`` is a no-op (default ``False``).
    id : str or None
        Optional unique identifier for this step.

    Attributes
    ----------
    _selected_features : list of str
        Feature names selected by the knockoff filter after ``prep()``.
    _knockoff_stats : dict
        Mapping of feature name → W-statistic value (float).  Higher absolute
        values indicate stronger evidence for selection.
    _is_fitted : bool
        ``True`` after ``prep()`` completes successfully.

    Raises
    ------
    ImportError
        If ``knockpy`` is not installed and ``prep()`` is called.
    sklearn.exceptions.NotFittedError
        If ``bake()`` is called before ``prep()``.
    ValueError
        If the outcome column is missing from the training data, or if no
        numeric candidate columns are found.

    Notes
    -----
    When ``fdr_level`` is so strict that no features pass the threshold, a
    fallback keeps the single feature with the highest W-statistic and emits a
    ``UserWarning``.  This prevents downstream steps from receiving an empty
    feature set.

    Examples
    --------
    >>> from py_recipes import recipe
    >>> rec = recipe("y ~ .", train_df)
    >>> rec = rec.step_select_knockoff(outcome="y", fdr_level=0.1)
    >>> prepped = rec.prep(train_df)
    >>> baked = prepped.bake(train_df)
    """

    #: Declared supervision contract (needs the outcome in prep).
    is_supervised = True

    outcome: str
    fdr_level: float = 0.1
    ko_type: str = "gaussian"  # 'gaussian' | 'fx'
    statistic: str = "lasso"  # lasso | ridge | ols | margcorr | lsm | dlasso | randomforest
    seed: int = 42
    columns: Union[None, str, List[str], Callable] = None
    skip: bool = False
    id: Optional[str] = None

    # Internal fitted state — not user-facing parameters
    _selected_features: List[str] = field(default_factory=list, init=False, repr=False)
    _knockoff_stats: dict = field(default_factory=dict, init=False, repr=False)
    _all_candidate_columns: List[str] = field(default_factory=list, init=False, repr=False)
    _is_fitted: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        # knockpy rejects an unknown fstat with an exception that prep()'s
        # broad fallback turns into "keep every column, no FDR control". Fail
        # at construction instead so a typo cannot silently disable selection.
        if isinstance(self.statistic, str) and self.statistic not in _VALID_STATISTICS:
            raise ValueError(
                f"StepSelectKnockoff: unknown statistic {self.statistic!r}; "
                f"expected one of {sorted(_VALID_STATISTICS)}"
            )

    # ------------------------------------------------------------------
    # Column resolution
    # ------------------------------------------------------------------

    def _resolve_columns(self, data: pd.DataFrame) -> List[str]:
        """Return the list of candidate feature columns, excluding the outcome."""
        if self.columns is None:
            candidates = [
                c
                for c in data.columns
                if c != self.outcome
                and pd.api.types.is_numeric_dtype(data[c])
                and not pd.api.types.is_datetime64_any_dtype(data[c])
            ]
            return candidates
        elif callable(self.columns):
            result = self.columns(data)
            return [c for c in result if c != self.outcome]
        elif isinstance(self.columns, str):
            return [self.columns]
        else:
            return [c for c in list(self.columns) if c != self.outcome]

    # ------------------------------------------------------------------
    # prep
    # ------------------------------------------------------------------

    def prep(self, data: pd.DataFrame, training: bool = True) -> "StepSelectKnockoff":
        """
        Fit the knockoff filter on *data*.

        Parameters
        ----------
        data : pd.DataFrame
            Training data containing both predictor and outcome columns.
        training : bool
            When ``False`` this is a no-op — returns self unchanged.

        Returns
        -------
        StepSelectKnockoff
            A new fitted instance (dataclass replace pattern).
        """
        if self.skip:
            return self

        if not training:
            if not self._is_fitted:
                raise RuntimeError(
                    "prep(training=False) called on unfitted StepSelectKnockoff — "
                    "call prep(training=True) first."
                )
            return self

        # --- Guard: knockpy must be installed ------------------------------------
        try:
            import knockpy  # noqa: F401 — import check
        except ImportError as exc:
            raise ImportError(
                "knockpy is required for StepSelectKnockoff. " "Install with: pip install knockpy"
            ) from exc

        # --- Guard: outcome column present ---------------------------------------
        if self.outcome not in data.columns:
            raise ValueError(
                f"StepSelectKnockoff: outcome column '{self.outcome}' "
                f"not found in data columns: {list(data.columns)}"
            )

        # --- Resolve candidate columns -------------------------------------------
        feat_cols = self._resolve_columns(data)

        if not feat_cols:
            warnings.warn(
                "StepSelectKnockoff: no numeric candidate columns found; " "keeping all columns.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", [])
            object.__setattr__(prepared, "_knockoff_stats", {})
            object.__setattr__(prepared, "_all_candidate_columns", [])
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        # --- Drop rows with NaN in any used column --------------------------------
        used_cols = feat_cols + [self.outcome]
        clean = data[used_cols].dropna()
        if len(clean) < max(len(feat_cols) + 1, 10):
            warnings.warn(
                f"StepSelectKnockoff: only {len(clean)} non-NaN rows after dropping "
                "missing values; keeping all candidate columns as fallback.",
                UserWarning,
                stacklevel=2,
            )
            prepared = replace(self)
            object.__setattr__(prepared, "_selected_features", list(feat_cols))
            object.__setattr__(prepared, "_knockoff_stats", {c: float("nan") for c in feat_cols})
            object.__setattr__(prepared, "_all_candidate_columns", feat_cols)
            object.__setattr__(prepared, "_is_fitted", True)
            return prepared

        X_feat = clean[feat_cols].to_numpy(dtype=np.float64)
        y_arr = clean[self.outcome].to_numpy(dtype=np.float64)

        # --- Run knockoff filter --------------------------------------------------
        import knockpy as kp

        # Set seed for reproducibility — knockpy uses numpy random under the hood.
        # SG-1: seeding the GLOBAL numpy RNG permanently perturbs the caller's
        # stream mid-pipeline, so save and restore it around the knockoff run
        # (the only step that consumes global randomness). The finally restores
        # state on both the success fall-through and the except early-return.
        _rng_state = np.random.get_state()
        np.random.seed(self.seed)

        try:
            try:
                # The argsort-stable compat shim lets knockpy's NumPy-2.0-style
                # ``np.argsort(stable=...)`` calls run on NumPy < 2.0 instead of
                # raising TypeError (which would silently keep all features and
                # defeat the FDR guarantee).
                with _argsort_stable_compat():
                    kfilter = kp.KnockoffFilter(ksampler=self.ko_type, fstat=self.statistic)
                    kfilter.forward(X=X_feat, y=y_arr, fdr=self.fdr_level)
            except Exception as exc:
                _np2_hint = ""
                if isinstance(exc, TypeError) and "stable" in str(exc):
                    _np2_hint = (
                        " This looks like a NumPy/knockpy argsort(stable=...) "
                        "version mismatch; the built-in compatibility shim should "
                        "handle it — if you still see this, upgrade knockpy or "
                        "align your NumPy version."
                    )
                warnings.warn(
                    f"StepSelectKnockoff: knockpy raised an error ({exc}); "
                    f"keeping all candidate columns as fallback (FDR control "
                    f"is NOT applied).{_np2_hint}",
                    UserWarning,
                    stacklevel=2,
                )
                prepared = replace(self)
                object.__setattr__(prepared, "_selected_features", list(feat_cols))
                object.__setattr__(
                    prepared, "_knockoff_stats", {c: float("nan") for c in feat_cols}
                )
                object.__setattr__(prepared, "_all_candidate_columns", feat_cols)
                object.__setattr__(prepared, "_is_fitted", True)
                return prepared
        finally:
            np.random.set_state(_rng_state)

        # --- Extract W-statistics and selected features --------------------------
        # kfilter.W: array of W-statistics (one per feature)
        # kfilter.rejections: float32 array — 1.0 = selected, 0.0 = rejected
        w_stats = kfilter.W  # shape (p,)
        rejections = kfilter.rejections  # shape (p,)

        # Build the knockoff stats dict (all features, not just selected)
        knockoff_stats = {feat_cols[i]: float(w_stats[i]) for i in range(len(feat_cols))}

        # Determine selected indices
        selected_mask = rejections.astype(bool)
        selected_indices = np.where(selected_mask)[0].tolist()

        if not selected_indices:
            # Fallback: FDR threshold was too strict; keep top-1 by W-statistic
            warnings.warn(
                f"StepSelectKnockoff: no features selected at fdr_level={self.fdr_level}; "
                "falling back to the feature with the highest W-statistic.",
                UserWarning,
                stacklevel=2,
            )
            top_idx = int(np.argmax(w_stats))
            selected = [feat_cols[top_idx]]
        else:
            selected = [feat_cols[i] for i in selected_indices]

        prepared = replace(self)
        object.__setattr__(prepared, "_selected_features", selected)
        object.__setattr__(prepared, "_knockoff_stats", knockoff_stats)
        object.__setattr__(prepared, "_all_candidate_columns", feat_cols)
        object.__setattr__(prepared, "_is_fitted", True)
        return prepared

    # ------------------------------------------------------------------
    # bake
    # ------------------------------------------------------------------

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply the fitted knockoff filter to *data*.

        Retains only the selected feature columns plus any columns that were
        not part of the candidate pool at ``prep()`` time (e.g., the outcome
        column, datetime columns, columns added by upstream steps).

        Parameters
        ----------
        data : pd.DataFrame

        Returns
        -------
        pd.DataFrame

        Raises
        ------
        sklearn.exceptions.NotFittedError
            If called before ``prep()``.
        """
        from sklearn.exceptions import NotFittedError

        if self.skip:
            return data

        if not self._is_fitted:
            raise NotFittedError(
                "StepSelectKnockoff has not been fitted. " "Call prep() before bake()."
            )

        keep_cols = []
        for col in data.columns:
            if col in self._selected_features:
                keep_cols.append(col)
            elif col == self.outcome:
                # Always keep the outcome column when present
                keep_cols.append(col)
            elif col not in self._all_candidate_columns:
                # Column was not a candidate at prep time (datetime, extra, etc.)
                # — preserve it so we don't silently drop non-feature columns.
                keep_cols.append(col)
            # else: it was a candidate but not selected → drop it

        return data[keep_cols].copy()

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    def get_selected_features(self) -> List[str]:
        """Return selected feature names.  Raises if not fitted."""
        if not self._is_fitted:
            raise ValueError(
                "StepSelectKnockoff must be fitted before accessing selected features. "
                "Call prep() first."
            )
        return list(self._selected_features)

    def get_knockoff_stats(self) -> dict:
        """Return {feature: W-statistic} dict.  Raises if not fitted."""
        if not self._is_fitted:
            raise ValueError(
                "StepSelectKnockoff must be fitted before accessing knockoff stats. "
                "Call prep() first."
            )
        return dict(self._knockoff_stats)
