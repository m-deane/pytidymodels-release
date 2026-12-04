"""
SensitivityResult dataclass.

Carries the tidy outputs of any sensitivity analysis call. Always exposes a
``scores`` DataFrame; methods that produce per-grid data (PDP, ICE, ALE, OAT)
also populate ``curves``.

The schema is the union of the existing py_story.analysis conventions and the
new fields needed for cross-method comparison. See the integration plan in
.claude_plans for the full column dictionary.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple
import pickle

import numpy as np
import pandas as pd

# Column ordering used when normalizing scores frames returned by engines.
_SCORES_COLUMNS = [
    "feature",
    "baked_feature",
    "method",
    "importance",
    "importance_std",
    "rank",
    "importance_category",
    "model",
    "model_id",
    "group",
    "direction",
    "sign_elasticity",
    "n_samples_used",
]

# Column ordering used when normalizing curves frames returned by engines.
_CURVES_COLUMNS = [
    "feature",
    "baked_feature",
    "observation_id",
    "feature_value",
    "effect",
    "n_samples",
    "method",
    "model",
    "model_id",
    "group",
]


@dataclass
class SensitivityResult:
    """
    Tidy result of a sensitivity analysis call.

    Attributes
    ----------
    method:
        Identifier of the method that produced this result: one of
        ``py_sensitivity.SUPPORTED_METHODS`` (``'pfi'``, ``'morris'``,
        ``'pdp'``, ``'ice'``, ``'ale'``, ``'oat'``, ``'tornado'``,
        ``'elasticity'``, ``'pdp_2d'``, ``'ale_2d'``, ``'h_statistic'``).
    perturb:
        Perturbation strategy used: ``'baked'`` or ``'raw'``.
    scores:
        Tidy per-feature score frame. Always present. See module docstring
        for the schema.
    curves:
        Optional per-grid frame for methods that produce shape information:
        ``pdp``, ``ice``, ``ale``, ``pdp_2d``, ``ale_2d``, and ``oat`` and
        ``tornado`` when they record a sweep. ``None`` for ``pfi``,
        ``morris``, ``elasticity`` and ``h_statistic``.
    metadata:
        Free-form dict of run metadata: ``n_repeats``, ``random_state``,
        ``sample_size``, ``excluded_features``, ``duration_ms``, etc.

    Notes
    -----
    ``scores`` has one fixed ``importance_std`` column, but what it measures
    depends on ``method``. Only PFI's value is sampling noise.

    ================  ==========================================================
    method            ``importance_std``
    ================  ==========================================================
    ``pfi``           Standard deviation (``ddof=0``) of the score drop over the
                      ``n_repeats`` shuffles: repeat-to-repeat noise.
    ``pdp``           ``NaN`` (no spread is computed).
    ``ice``           Mean over grid points of the cross-observation standard
                      deviation of the centred curves: heterogeneity between
                      rows, not noise.
    ``ale``           ``NaN``.
    ``oat``           Standard deviation of the effects along the shock grid
                      (scenario engine): spread of the response, not noise.
    ``tornado``       ``NaN`` (scenario engine).
    ``elasticity``    ``NaN`` (scenario engine).
    ``h_statistic``   ``NaN`` (the engine writes no spread; see the
                      ``h_squared`` / ``h_stat`` columns).
    ``morris``        ``sigma``, the standard deviation of the elementary
                      effects: a measure of non-linearity or interaction.
    ``pdp_2d``        Standard deviation of the centred 2-D surface.
    ``ale_2d``        Weighted standard deviation of the 2-D ALE surface about
                      its weighted mean.
    ================  ==========================================================

    ``NaN`` also appears for features an engine could not score. In a
    :func:`~py_sensitivity.compare_sensitivity` result, the ``'__aggregate__'``
    rows (model ``'aggregate_<fn>'``) carry the spread between models, not
    repeat noise, even when ``method='pfi'``. Use :meth:`confidence_intervals`
    for intervals; it returns bounds for per-model PFI rows only (not
    ``__aggregate__`` rows).
    """

    method: str
    perturb: str
    scores: pd.DataFrame
    curves: Optional[pd.DataFrame] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        # Normalize the scores frame into the canonical column ordering,
        # filling missing optional columns with sensible defaults so that
        # downstream concat / plot code can rely on the schema.
        self.scores = _normalize_scores(self.scores, self.method)
        if self.curves is not None:
            self.curves = _normalize_curves(self.curves, self.method)

    def to_frames(self) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Return ``(scores, curves)`` as a tuple. Convenience for callers that
        prefer flat frames over the dataclass wrapper (e.g. MCP serialization).
        """
        return self.scores, self.curves

    def top_n(self, n: int = 10) -> pd.DataFrame:
        """
        Return the top ``n`` features by importance, preserving rank.

        If the result has a ``model_id`` or ``group`` column with multiple
        values, the top ``n`` are taken within each group.
        """
        if self.scores.empty:
            return self.scores.copy()

        group_cols = [c for c in ("model_id", "group") if _has_real_values(self.scores, c)]

        if group_cols:
            return (
                self.scores.sort_values(group_cols + ["rank"])
                .groupby(group_cols, sort=False, group_keys=False)
                .head(n)
                .reset_index(drop=True)
            )

        return self.scores.sort_values("rank").head(n).reset_index(drop=True)

    def filter_variables(self, variables: Sequence[str]) -> "SensitivityResult":
        """
        Return a new ``SensitivityResult`` filtered to the requested variables.

        Filtering is applied to both the scores and curves frames using the
        user-facing ``feature`` column.
        """
        wanted = set(variables)
        scores = self.scores[self.scores["feature"].isin(wanted)].reset_index(drop=True)
        curves = None
        if self.curves is not None:
            curves = self.curves[self.curves["feature"].isin(wanted)].reset_index(drop=True)
        return SensitivityResult(
            method=self.method,
            perturb=self.perturb,
            scores=scores,
            curves=curves,
            metadata=dict(self.metadata),
        )

    def confidence_intervals(self, alpha: float = 0.05) -> pd.DataFrame:
        """Return scores with ``ci_lower`` and ``ci_upper`` columns.

        Only permutation importance (``method='pfi'``) has an
        ``importance_std`` that measures repeat-to-repeat noise, so only
        PFI rows get an interval: a t-interval at the ``1 - alpha`` level
        over the ``n_repeats`` shuffles, read from ``metadata``. The PFI
        engine stores ``importance_std`` as ``np.std`` with ``ddof=0`` (the
        sklearn convention), so the standard error is
        ``importance_std / sqrt(n_repeats - 1)``, the sample standard
        deviation over ``sqrt(n_repeats)``.

        The bounds are ``NaN`` when the interval would mean nothing:
        for other methods (the OAT spread along the shock grid, Morris
        ``sigma`` and the 2-D surface spread are not sampling noise), when
        ``importance_std`` is missing, when ``n_repeats`` is absent from
        ``metadata`` or below 2, and for ``'__aggregate__'`` rows of a
        :func:`~py_sensitivity.compare_sensitivity` result, whose
        ``importance_std`` is the spread between models.

        Parameters
        ----------
        alpha:
            Significance level (default 0.05 → 95% CIs).

        Returns
        -------
        DataFrame:
            Copy of ``self.scores`` with ``ci_lower`` and ``ci_upper`` added.
        """
        df = self.scores.copy()
        df["ci_lower"] = np.nan
        df["ci_upper"] = np.nan

        n_repeats = self.metadata.get("n_repeats")
        if (
            self.method != "pfi"
            or "importance_std" not in df.columns
            or df["importance_std"].isna().all()
            or n_repeats is None
            or int(n_repeats) < 2
        ):
            return df

        n_repeats = int(n_repeats)
        rows = pd.Series(True, index=df.index)
        for col in ("model_id", "group"):
            if col in df.columns:
                rows &= ~(df[col].astype(object) == "__aggregate__").fillna(False)

        from scipy import stats as sp_stats

        se = df["importance_std"].astype(float) / np.sqrt(n_repeats - 1)
        t_crit = sp_stats.t.ppf(1 - alpha / 2, n_repeats - 1)

        df.loc[rows, "ci_lower"] = (df["importance"] - t_crit * se)[rows]
        df.loc[rows, "ci_upper"] = (df["importance"] + t_crit * se)[rows]
        return df

    def plot(self, plot_type: Optional[str] = None, **kwargs: Any):
        """
        Render a Plotly figure summarizing this result.

        Dispatches to :func:`py_sensitivity.plots.plot_sensitivity` which
        picks a sensible default plot type based on the method: bar chart
        for importance methods (PFI, Morris, elasticity), line chart for
        curve methods (PDP, ICE, ALE, OAT), and tornado for tornado.

        ``pdp_2d`` and ``ale_2d`` get a heatmap. Pass
        ``plot_type='importance_bar' | 'curve_line' | 'heatmap' |
        'tornado_chart' | 'morris_ee_scatter'`` to override.
        """
        from py_sensitivity.plots import plot_sensitivity

        return plot_sensitivity(self, plot_type=plot_type, **kwargs)

    def to_pickle(self, path: str) -> None:
        """
        Persist this result to ``path`` via pickle.

        Pickle is convenient for round-tripping pandas DataFrames with
        exotic dtypes, but **pickle files must not be loaded from
        untrusted sources** — ``pickle.load`` executes arbitrary code
        embedded in the file during deserialization. Only use
        ``to_pickle``/``from_pickle`` for artefacts you produced yourself
        or received over a trusted channel. For cross-process or
        cross-service transport, prefer explicit DataFrame serialization
        (``result.scores.to_parquet(...)``, ``result.scores.to_json(...)``).
        """
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @classmethod
    def from_pickle(cls, path: str) -> "SensitivityResult":
        """
        Load a previously-persisted result from ``path``.

        .. warning::

            ``pickle.load`` executes arbitrary code contained in the file.
            Only call this on files you trust — an attacker who can write
            to ``path`` can execute arbitrary Python as the current
            process. The ``isinstance`` check below runs *after* the
            payload has already been unpickled and so provides no
            protection against malicious input.
        """
        with open(path, "rb") as fh:
            obj = pickle.load(fh)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SensitivityResult at {path}, got {type(obj).__name__}")
        return obj

    def __repr__(self) -> str:
        n_features = len(self.scores) if self.scores is not None else 0
        n_curve_rows = len(self.curves) if self.curves is not None else 0
        return (
            f"SensitivityResult(method={self.method!r}, perturb={self.perturb!r}, "
            f"features={n_features}, curve_rows={n_curve_rows})"
        )


def _normalize_scores(scores: pd.DataFrame, method: str) -> pd.DataFrame:
    """Fill missing optional columns and reorder to the canonical schema."""
    if scores is None or scores.empty:
        return pd.DataFrame(columns=_SCORES_COLUMNS)

    df = scores.copy()

    if "method" not in df.columns:
        df["method"] = method
    if "baked_feature" not in df.columns:
        df["baked_feature"] = df["feature"]
    if "importance_std" not in df.columns:
        df["importance_std"] = float("nan")
    if "rank" not in df.columns:
        df = df.sort_values("importance", ascending=False).reset_index(drop=True)
        df["rank"] = _rank_finite(df["importance"])
    if "importance_category" not in df.columns:
        df["importance_category"] = _categorize(df["rank"], len(df), df["importance"])
    if "model" not in df.columns:
        df["model"] = ""
    if "model_id" not in df.columns:
        df["model_id"] = pd.NA
    if "group" not in df.columns:
        df["group"] = pd.NA
    if "direction" not in df.columns:
        df["direction"] = pd.NA
    if "sign_elasticity" not in df.columns:
        df["sign_elasticity"] = float("nan")
    if "n_samples_used" not in df.columns:
        df["n_samples_used"] = pd.NA

    # Reorder; keep any extra columns the engine may have added at the end.
    extra = [c for c in df.columns if c not in _SCORES_COLUMNS]
    return df[_SCORES_COLUMNS + extra].reset_index(drop=True)


def _normalize_curves(curves: pd.DataFrame, method: str) -> pd.DataFrame:
    """Fill missing optional columns and reorder to the canonical curves schema."""
    if curves is None or curves.empty:
        return pd.DataFrame(columns=_CURVES_COLUMNS)

    df = curves.copy()

    if "method" not in df.columns:
        df["method"] = method
    if "baked_feature" not in df.columns:
        df["baked_feature"] = df["feature"]
    if "observation_id" not in df.columns:
        df["observation_id"] = -1
    if "n_samples" not in df.columns:
        df["n_samples"] = pd.NA
    if "model" not in df.columns:
        df["model"] = ""
    if "model_id" not in df.columns:
        df["model_id"] = pd.NA
    if "group" not in df.columns:
        df["group"] = pd.NA

    extra = [c for c in df.columns if c not in _CURVES_COLUMNS]
    return df[_CURVES_COLUMNS + extra].reset_index(drop=True)


def _finite_mask(importance: pd.Series) -> pd.Series:
    """True where ``importance`` is a finite number (not NaN, None or +/-inf)."""
    import numpy as np

    values = pd.to_numeric(importance, errors="coerce").to_numpy(dtype=float)
    return pd.Series(np.isfinite(values), index=importance.index)


def _rank_finite(importance: pd.Series) -> pd.Series:
    """
    Ranks ``1..k`` for a frame already sorted by descending importance.

    A non-finite importance (NaN / inf) is not a score, so it gets no rank
    (``<NA>``) and the finite rows are numbered among themselves. When every
    importance is finite the result is the plain integer ``1..n`` it has
    always been; the nullable ``Int64`` dtype appears only when a rank is
    missing.
    """
    finite = _finite_mask(importance)
    if bool(finite.all()):
        return pd.Series(range(1, len(importance) + 1), index=importance.index)
    ranks = pd.Series(pd.NA, index=importance.index, dtype="Int64")
    ranks[finite] = range(1, int(finite.sum()) + 1)
    return ranks


def _categorize(
    ranks: pd.Series, n_features: int, importance: Optional[pd.Series] = None
) -> pd.Series:
    """
    Assign 'critical' / 'moderate' / 'minor' categories using the same cutoff
    rule as ``py_story.analysis.importance``: top 20% critical, next 30%
    moderate, rest minor.

    When ``importance`` is given, two rows are taken out of the rank bands:

    * a non-finite importance (NaN / inf) is labelled ``'undefined'``: the
      score could not be computed, so it has no band, and it is not counted
      when the 20% / 50% cutoffs are sized;
    * an importance ``<= 0`` is labelled ``'minor'`` whatever its rank: the
      variable showed no measurable effect, so being first of one (or first
      of a set that are all zero) does not make it critical.

    With a single analysed variable the rank rule always gives ``'critical'``
    (rank 1 is within the top 20% of one); that still holds for a positive
    finite importance, and the label then says nothing about magnitude.
    """
    if n_features == 0:
        return pd.Series([], dtype=object)

    import numpy as np

    if importance is None:
        finite = pd.Series(True, index=ranks.index)
        n_ranked = n_features
    else:
        finite = _finite_mask(importance).set_axis(ranks.index)
        n_ranked = int(finite.sum())

    critical_threshold = int(np.ceil(n_ranked * 0.2))
    moderate_threshold = int(np.ceil(n_ranked * 0.5))

    rank_values = pd.to_numeric(ranks, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    out = pd.Series(["minor"] * n_features, index=ranks.index, dtype=object)
    out[rank_values <= moderate_threshold] = "moderate"
    out[rank_values <= critical_threshold] = "critical"
    if importance is not None:
        values = pd.to_numeric(importance, errors="coerce").to_numpy(dtype=float)
        out[values <= 0] = "minor"
        out[~finite.to_numpy()] = "undefined"
    return out


def _has_real_values(df: pd.DataFrame, col: str) -> bool:
    """True if column exists and contains at least one non-null value."""
    return col in df.columns and df[col].notna().any()
