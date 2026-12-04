"""
IterationState: round-over-round reiteration state manager for WorkflowSet loops.

Persists ``collect_metrics()`` results across rounds as JSON so that:
  - the shortlist of best workflow IDs is retained between sessions
  - metric thresholds carry forward to prune new candidates
  - formulas / configurations already tried are not repeated
  - convergence can be detected automatically

Typical pattern::

    from py_workflows.iteration_state import IterationState

    state = IterationState.load("search_state.json")

    for round_num in range(1, 6):
        # build and fit a WorkflowSet for this round …
        metrics_df = ws_results.collect_metrics()
        converged = state.update(metrics_df, primary_metric="rmse", minimize=True)
        state.save("search_state.json")
        if converged:
            print(f"Converged at round {round_num}")
            break
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class IterationState:
    """
    Lightweight round-over-round state manager for iterative WorkflowSet searches.

    Attributes
    ----------
    current_round : int
        Current (most recently completed) round number.  Starts at 0.
    best_metric_history : list of float
        Best primary-metric value *of each round* (index 0 = round 1); this is
        a per-round log, not the running best (see ``best_score``).
    best_wflow_id : str or None
        ``wflow_id`` of the best workflow found so far (running best).
    shortlist_ids : list of str
        Top-N ``wflow_id`` strings from the most recent round.
    formulas_tried : list of str
        Accumulating list of formula strings already evaluated.
    extra : dict
        Freeform dict for arbitrary user data (e.g. per-round config choices).
    convergence_threshold : float
        Minimum relative improvement in the primary metric required to
        continue.  If the improvement between the last two rounds is below
        this value, ``update()`` returns ``True`` (``stop_reason="converged"``).
        Only a round that *improves* on the running best can converge; a
        round that is equal or worse never does.  Default 1e-4 (0.01%).
    patience : int
        Number of consecutive rounds that fail to improve on the running
        best before ``update()`` returns ``True`` with
        ``stop_reason="no_improvement"``.  Default 2.
    best_score, best_formula, best_round, best_wflow_id
        The running best: replaced only when a round strictly improves on
        it, so a worse later round never displaces it.  ``best_formula`` is
        only known when the metrics frame has a ``formula`` column.
    rounds_without_improvement : int
        Consecutive non-improving rounds so far.
    stop_reason : {None, "converged", "no_improvement"}
        Why the most recent ``update()`` asked to stop (None = keep going).
    best_se : float or None
        Standard error (``std / sqrt(n)`` over resamples) of the running
        best's primary metric.  None when the metrics frame has no
        ``std``/``n`` columns.  Reporting only: selection and stopping use
        the mean.
    n_near_ties : int or None
        Number of *other* evaluated candidates (all rounds) whose mean is
        within one ``best_se`` of ``best_score``.  A large value means the
        winner is not clearly separated from the rest.
    score_table : list of dict
        One row per evaluated workflow and round: ``wflow_id``, ``formula``,
        ``round``, ``mean``, ``std_err``, ``n``.
    fingerprint : dict or None
        Data / resample fingerprint of the search that produced this state
        (see :func:`search_fingerprint`).  Checked on resume by
        :meth:`check_fingerprint`; scores are only comparable across
        rounds when the rows and folds are the same.

    Parameters
    ----------
    convergence_threshold : float, optional
        Override the convergence threshold (default 1e-4).

    Examples
    --------
    >>> state = IterationState(convergence_threshold=1e-3)
    >>> converged = state.update(metrics_df, primary_metric="rmse", minimize=True)
    >>> state.save("state.json")
    >>> # --- next session ---
    >>> state = IterationState.load("state.json")
    """

    current_round: int = 0
    best_metric_history: List[float] = field(default_factory=list)
    best_wflow_id: Optional[str] = None
    shortlist_ids: List[str] = field(default_factory=list)
    formulas_tried: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)
    convergence_threshold: float = 1e-4
    patience: int = 2
    best_score: Optional[float] = None
    best_formula: Optional[str] = None
    best_round: Optional[int] = None
    rounds_without_improvement: int = 0
    stop_reason: Optional[str] = None
    minimize: Optional[bool] = None
    best_se: Optional[float] = None
    n_near_ties: Optional[int] = None
    score_table: List[Dict[str, Any]] = field(default_factory=list)
    fingerprint: Optional[Dict[str, Any]] = None

    # ------------------------------------------------------------------
    # Update
    # ------------------------------------------------------------------

    def update(
        self,
        metrics_df: pd.DataFrame,
        primary_metric: str = "rmse",
        minimize: bool = True,
        top_n: int = 5,
    ) -> bool:
        """
        Consume a ``collect_metrics()`` DataFrame and advance the state.

        The DataFrame must have at least the columns ``wflow_id`` and
        ``metric`` / ``mean`` (the standard ``collect_metrics()`` output).

        Parameters
        ----------
        metrics_df : pd.DataFrame
            Output of ``WorkflowSetResults.collect_metrics()``.
        primary_metric : str, default ``"rmse"``
            Column name of the metric to optimise.  Must appear in the
            ``"metric"`` column of ``metrics_df``.
        minimize : bool, default ``True``
            ``True`` → lower is better (RMSE, MAE); ``False`` → higher is
            better (R²).
        top_n : int, default 5
            Number of top workflow IDs to retain in ``shortlist_ids``.

        Returns
        -------
        bool
            ``True`` if the search has converged (improvement in the
            primary metric fell below ``convergence_threshold``).

        Raises
        ------
        ValueError
            If ``primary_metric`` is not found in ``metrics_df``.
        """
        required_cols = {"wflow_id", "metric", "mean"}
        missing = required_cols - set(metrics_df.columns)
        if missing:
            raise ValueError(
                f"IterationState.update(): metrics_df is missing columns: {missing}. "
                "Pass the output of WorkflowSetResults.collect_metrics()."
            )

        metric_rows = metrics_df[metrics_df["metric"] == primary_metric]
        if metric_rows.empty:
            available = metrics_df["metric"].unique().tolist()
            raise ValueError(
                f"IterationState.update(): primary_metric '{primary_metric}' not found "
                f"in metrics_df. Available metrics: {available}"
            )

        # Pivot to get best value per workflow
        agg = (
            metric_rows.groupby("wflow_id")["mean"]
            .mean()
            .reset_index()
            .rename(columns={"mean": primary_metric})
        )

        has_se = {"std", "n"} <= set(metric_rows.columns)
        if has_se:
            se_parts = metric_rows.groupby("wflow_id")[["std", "n"]].mean()
            se = se_parts["std"] / se_parts["n"].clip(lower=1).pow(0.5)
            agg["_std_err"] = agg["wflow_id"].map(se)
            agg["_n"] = agg["wflow_id"].map(se_parts["n"])

        if minimize:
            best_row = agg.loc[agg[primary_metric].idxmin()]
            top = agg.nsmallest(top_n, primary_metric)
        else:
            best_row = agg.loc[agg[primary_metric].idxmax()]
            top = agg.nlargest(top_n, primary_metric)

        round_best_value = float(best_row[primary_metric])
        round_best_id = str(best_row["wflow_id"])
        self.shortlist_ids = top["wflow_id"].tolist()
        self.best_metric_history.append(round_best_value)
        self.current_round += 1
        self.minimize = bool(minimize)

        # Collect any formula strings present in the metrics DataFrame
        round_best_formula: Optional[str] = None
        if "formula" in metrics_df.columns:
            new_formulas = metrics_df["formula"].dropna().unique().tolist()
            for f in new_formulas:
                if f not in self.formulas_tried:
                    self.formulas_tried.append(f)
            match = metrics_df.loc[
                (metrics_df["wflow_id"].astype(str) == round_best_id)
                & metrics_df["formula"].notna(),
                "formula",
            ]
            if len(match):
                round_best_formula = str(match.iloc[0])

        # Per-candidate score table (all rounds) for SE reporting / audit.
        formula_by_id: Dict[str, str] = {}
        if "formula" in metrics_df.columns:
            fm = metrics_df.loc[metrics_df["formula"].notna(), ["wflow_id", "formula"]]
            formula_by_id = dict(zip(fm["wflow_id"].astype(str), fm["formula"].astype(str)))
        round_best_se: Optional[float] = None
        for _, r in agg.iterrows():
            wid = str(r["wflow_id"])
            std_err = _finite_or_none(r["_std_err"]) if has_se else None
            n_val = _finite_or_none(r["_n"]) if has_se else None
            self.score_table.append(
                {
                    "wflow_id": wid,
                    "formula": formula_by_id.get(wid),
                    "round": self.current_round,
                    "mean": float(r[primary_metric]),
                    "std_err": std_err,
                    "n": int(n_val) if n_val is not None else None,
                }
            )
            if wid == round_best_id:
                round_best_se = std_err

        # Running best: replaced only on strict improvement.
        prev = self.best_score
        if prev is None:
            improved = True
        elif minimize:
            improved = round_best_value < prev
        else:
            improved = round_best_value > prev

        self.stop_reason = None
        if improved:
            self.best_score = round_best_value
            self.best_wflow_id = round_best_id
            self.best_formula = round_best_formula
            self.best_round = self.current_round
            self.best_se = round_best_se
            self.rounds_without_improvement = 0
            if prev is not None:
                gain = (prev - round_best_value) if minimize else (round_best_value - prev)
                denom = abs(prev) if abs(prev) > 1e-15 else 1.0
                rel_improvement = gain / denom
                if rel_improvement < self.convergence_threshold:
                    self.stop_reason = "converged"
                    warnings.warn(
                        f"IterationState: convergence detected at round "
                        f"{self.current_round}. Relative improvement = "
                        f"{rel_improvement:.2e} < threshold "
                        f"{self.convergence_threshold:.2e}.",
                        UserWarning,
                        stacklevel=2,
                    )
        else:
            self.rounds_without_improvement += 1
            if self.rounds_without_improvement >= self.patience:
                self.stop_reason = "no_improvement"
                warnings.warn(
                    f"IterationState: no improvement on the running best "
                    f"({self.best_score}) for {self.rounds_without_improvement} "
                    f"consecutive rounds (patience={self.patience}) at round "
                    f"{self.current_round}.",
                    UserWarning,
                    stacklevel=2,
                )
        self.n_near_ties = self._count_near_ties(minimize)
        return self.stop_reason is not None

    def _count_near_ties(self, minimize: bool) -> Optional[int]:
        """Other candidates (all rounds) within one ``best_se`` of the running best."""
        if self.best_se is None or self.best_score is None:
            return None
        count = 0
        for row in self.score_table:
            if row["wflow_id"] == self.best_wflow_id:
                continue
            gap = (row["mean"] - self.best_score) if minimize else (self.best_score - row["mean"])
            if gap <= self.best_se:
                count += 1
        return count

    # ------------------------------------------------------------------
    # Resume fingerprint
    # ------------------------------------------------------------------

    def check_fingerprint(self, fingerprint: Dict[str, Any], on_mismatch: str = "warn") -> bool:
        """
        Compare a resumed search's data/resample fingerprint with the stored one.

        Running-best scores and the stop rule are only meaningful when every
        round is scored on the same rows and folds.  Resuming with a different
        fold seed or changed data mixes incomparable scores (on the refinery
        spike, a resume on extended data stopped with ``no_improvement`` and
        returned a 2-term formula instead of the 6-term one).

        Parameters
        ----------
        fingerprint : dict
            Output of :func:`search_fingerprint` for the resumed search.
        on_mismatch : {"warn", "raise", "ignore"}, default "warn"
            ``"warn"`` emits a ``UserWarning`` naming the differing fields and
            adopts the new fingerprint; ``"raise"`` raises ``ValueError`` and
            leaves the state unchanged; ``"ignore"`` adopts silently.

        Returns
        -------
        bool
            True when there was no stored fingerprint (fresh or legacy state,
            which adopts this one) or it matches; False on a mismatch.
        """
        if on_mismatch not in {"warn", "raise", "ignore"}:
            raise ValueError(
                f"on_mismatch must be 'warn', 'raise' or 'ignore', got {on_mismatch!r}"
            )
        new = dict(fingerprint)
        if self.fingerprint is None:
            self.fingerprint = new
            return True
        keys = sorted(set(self.fingerprint) | set(new))
        diff = [k for k in keys if self.fingerprint.get(k) != new.get(k)]
        if not diff:
            return True
        detail = ", ".join(f"{k}: {self.fingerprint.get(k)!r} -> {new.get(k)!r}" for k in diff)
        msg = (
            f"IterationState: resume fingerprint mismatch ({detail}). The stored "
            f"running best ({self.best_score}) and history were scored on different "
            "rows/folds, so stop decisions and the returned best may not be "
            "comparable. Use the original data and resamples, or start a fresh state."
        )
        if on_mismatch == "raise":
            raise ValueError(msg)
        if on_mismatch == "warn":
            warnings.warn(msg, UserWarning, stacklevel=2)
        self.fingerprint = new
        return False

    @property
    def converged(self) -> bool:
        """True if the last update stopped on a negligible improvement."""
        return self.stop_reason == "converged"

    @property
    def no_improvement(self) -> bool:
        """True if the last update stopped because patience was exhausted."""
        return self.stop_reason == "no_improvement"

    # ------------------------------------------------------------------
    # Formula / ID helpers
    # ------------------------------------------------------------------

    def mark_formula_tried(self, formula: str) -> None:
        """Record a formula string as already evaluated."""
        if formula not in self.formulas_tried:
            self.formulas_tried.append(formula)

    def filter_new_formulas(self, candidates: List[str]) -> List[str]:
        """Return only the candidate formulas not yet in ``formulas_tried``."""
        tried_set = set(self.formulas_tried)
        return [f for f in candidates if f not in tried_set]

    def best_metric(self) -> Optional[float]:
        """Return the running-best primary metric value, or None."""
        if self.best_score is not None:
            return self.best_score
        if not self.best_metric_history:
            return None
        return self.best_metric_history[-1]

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        """
        Persist the state to a JSON file.

        The file is written atomically via a temp file so a crash mid-write
        cannot corrupt the previous state.

        Parameters
        ----------
        path : str
            Destination file path (created or overwritten).

        Examples
        --------
        >>> state.save("search_state.json")
        """
        path = os.fspath(path)
        tmp_path = path + ".tmp"
        payload = {
            "current_round": self.current_round,
            "best_metric_history": [
                v if not (isinstance(v, float) and math.isinf(v)) else str(v)
                for v in self.best_metric_history
            ],
            "best_wflow_id": self.best_wflow_id,
            "shortlist_ids": self.shortlist_ids,
            "formulas_tried": self.formulas_tried,
            "extra": _make_json_safe(self.extra),
            "convergence_threshold": self.convergence_threshold,
            "patience": self.patience,
            "best_score": _make_json_safe(self.best_score),
            "best_formula": self.best_formula,
            "best_round": self.best_round,
            "rounds_without_improvement": self.rounds_without_improvement,
            "stop_reason": self.stop_reason,
            "minimize": self.minimize,
            "best_se": _make_json_safe(self.best_se),
            "n_near_ties": self.n_near_ties,
            "score_table": _make_json_safe(self.score_table),
            "fingerprint": _make_json_safe(self.fingerprint),
        }
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
        os.replace(tmp_path, path)

    @classmethod
    def load(cls, path: str) -> "IterationState":
        """
        Load a previously saved state from a JSON file.

        If the file does not exist, returns a fresh ``IterationState``
        (round 0, empty history) so callers do not need to guard for the
        first run.

        Parameters
        ----------
        path : str
            Path to the JSON file previously written by ``.save()``.

        Returns
        -------
        IterationState

        Examples
        --------
        >>> state = IterationState.load("search_state.json")
        >>> print(state.current_round, state.best_wflow_id)
        """
        if not os.path.exists(path):
            return cls()

        with open(path, "r", encoding="utf-8") as fh:
            payload = json.load(fh)

        # Restore inf/nan encoded as strings
        def _restore(v: Any) -> float:
            if isinstance(v, str):
                return float(v)  # handles "inf", "-inf", "nan"
            return float(v)

        history = [_restore(v) for v in payload.get("best_metric_history", [])]

        # Legacy files (pre running-best) have no best_score: the old code
        # stored the last round's best as the best, so use that.
        raw_best = payload.get("best_score")
        if raw_best is not None:
            best_score: Optional[float] = _restore(raw_best)
        elif history:
            best_score = history[-1]
        else:
            best_score = None
        raw_round = payload.get("best_round")
        if raw_round is None and best_score is not None:
            raw_round = int(payload.get("current_round", len(history))) or None

        raw_se = payload.get("best_se")
        raw_ties = payload.get("n_near_ties")
        return cls(
            best_se=_restore(raw_se) if raw_se is not None else None,
            n_near_ties=int(raw_ties) if raw_ties is not None else None,
            score_table=[dict(r) for r in payload.get("score_table", [])],
            fingerprint=payload.get("fingerprint"),
            best_score=best_score,
            best_formula=payload.get("best_formula"),
            best_round=int(raw_round) if raw_round is not None else None,
            patience=int(payload.get("patience", 2)),
            rounds_without_improvement=int(payload.get("rounds_without_improvement", 0)),
            stop_reason=payload.get("stop_reason"),
            minimize=payload.get("minimize"),
            current_round=int(payload.get("current_round", 0)),
            best_metric_history=history,
            best_wflow_id=payload.get("best_wflow_id"),
            shortlist_ids=list(payload.get("shortlist_ids", [])),
            formulas_tried=list(payload.get("formulas_tried", [])),
            extra=dict(payload.get("extra", {})),
            convergence_threshold=float(payload.get("convergence_threshold", 1e-4)),
        )

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"IterationState("
            f"round={self.current_round}, "
            f"best_wflow_id={self.best_wflow_id!r}, "
            f"best_metric={self.best_metric()}, "
            f"best_formula={self.best_formula!r}, "
            f"shortlist={self.shortlist_ids[:3]!r}{'...' if len(self.shortlist_ids) > 3 else ''})"
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def search_fingerprint(data: pd.DataFrame, resamples: Any = None) -> Dict[str, Any]:
    """
    Fingerprint the data and resamples of a search, for resume checks.

    Returns a JSON-safe dict with ``n_rows``, ``n_cols``, ``data_hash`` (SHA-256
    prefix over column names and row values) and, when ``resamples`` is given,
    ``n_splits`` and ``resample_hash`` (hash of every split's analysis /
    assessment row indices).  The fold-index hash captures the resample seed,
    fold count and repeats without the resample object having to store them.

    Examples
    --------
    >>> fp = search_fingerprint(train, vfold_cv(train, v=5, seed=42))
    >>> state.check_fingerprint(fp)  # warns if a resumed search differs
    """
    import numpy as np

    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in data.columns]).encode())
    h.update(pd.util.hash_pandas_object(data, index=False).to_numpy().tobytes())
    fp: Dict[str, Any] = {
        "n_rows": int(len(data)),
        "n_cols": int(data.shape[1]),
        "data_hash": h.hexdigest()[:16],
        "n_splits": None,
        "resample_hash": None,
    }
    if resamples is None:
        return fp
    try:
        splits = list(getattr(resamples, "splits", None) or resamples)
        rh = hashlib.sha256()
        for sp in splits:
            inner = getattr(sp, "split", sp)
            for attr in ("in_id", "out_id"):
                idx = getattr(inner, attr, None)
                if idx is None:
                    raise AttributeError(attr)
                rh.update(np.asarray(idx, dtype=np.int64).tobytes())
                rh.update(b"|")
            rh.update(b"#")
        fp["n_splits"] = len(splits)
        fp["resample_hash"] = rh.hexdigest()[:16]
    except (AttributeError, TypeError):
        # Unknown resample type: fingerprint the data only.
        pass
    return fp


def _finite_or_none(v: Any) -> Optional[float]:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _make_json_safe(obj: Any) -> Any:
    """Recursively convert non-JSON-serialisable types to safe equivalents."""
    if isinstance(obj, dict):
        return {str(k): _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(v) for v in obj]
    if isinstance(obj, float):
        if math.isinf(obj) or math.isnan(obj):
            return str(obj)
        return obj
    # numpy scalar safety (numpy may not be installed in all environments)
    try:
        import numpy as np

        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
    except ImportError:
        pass
    return obj
