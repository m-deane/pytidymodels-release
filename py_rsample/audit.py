"""Leakage audit for resampling schemes.

``audit_resamples`` inspects the folds of a resampling object (``time_series_cv``,
``sliding_window`` / ``sliding_index`` / ``sliding_period``, ``walk_forward_cv``,
``purged_cv``, ``combinatorial_purged_cv``, ``vfold_cv``, ``group_vfold_cv``,
``validation_set``, ``manual_rset``, ...)
and returns structured findings instead of raising. It
is deterministic and has no dependency beyond pandas/numpy, so it can validate
a scheme proposed by a person, a script or an agent before any model is fitted.

Checks (error = leakage or unusable fold, warning = likely mistake, info = note):

* ``train_test_overlap`` (error): a row is in both the analysis and assessment set.
* ``empty_train`` / ``empty_test`` (error).
* ``unsorted_dates`` (error): the date column is not ascending, so positional
  windows do not mean what they say.
* ``test_not_after_train`` (error, forward schemes): the assessment window starts
  at or before the last training date.
* ``insufficient_gap`` (warning): fewer than ``target_horizon`` rows separate
  training and assessment rows, so labels built over that horizon overlap.
  Blocked schemes check every contiguous assessment run, so a combinatorial
  split with several test groups is held to that gap on each group.
* ``non_monotonic_folds`` (warning, forward schemes): later folds assess earlier data.
* ``group_leakage`` (error, grouped schemes): a group is in both train and test.
* ``unseen_group`` (info, forward schemes): assessed groups missing from training.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

_SEVERITIES = ("error", "warning", "info")
_SCHEMES = ("forward", "blocked", "random", "grouped")


@dataclass(frozen=True)
class AuditFinding:
    """One problem found in one fold (``fold`` is None for scheme-wide findings)."""

    severity: str
    code: str
    fold: Optional[str]
    message: str


@dataclass
class ResampleAudit:
    """Result of :func:`audit_resamples`."""

    scheme: str
    n_folds: int
    findings: List[AuditFinding] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """True when there are no error-level findings."""
        return not any(f.severity == "error" for f in self.findings)

    def to_dataframe(self) -> pd.DataFrame:
        cols = ["severity", "code", "fold", "message"]
        if not self.findings:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([{c: getattr(f, c) for c in cols} for f in self.findings])

    def to_dict(self) -> Dict[str, Any]:
        counts = {s: sum(f.severity == s for f in self.findings) for s in _SEVERITIES}
        return {
            "ok": self.ok,
            "scheme": self.scheme,
            "n_folds": self.n_folds,
            "counts": counts,
            "findings": [
                {"severity": f.severity, "code": f.code, "fold": f.fold, "message": f.message}
                for f in self.findings
            ],
        }


def _infer_scheme(splits: Any) -> str:
    name = type(splits).__name__
    if name in ("TimeSeriesCV", "WalkForwardCV", "SlidingResamples"):
        return "forward"
    if name == "ValidationSet" and getattr(splits, "time_ordered", False):
        return "forward"
    if name in ("PurgedCV", "CombinatorialPurgedCV"):
        return "blocked"
    if name == "VFoldCV":
        return "random"
    return "random"


def _contiguous_runs(ids: np.ndarray) -> List[tuple]:
    """``(start, end)`` inclusive index runs, splitting where positions jump by more than 1."""
    ordered = np.sort(np.unique(np.asarray(ids, dtype=int)))
    if ordered.size == 0:
        return []
    cuts = np.flatnonzero(np.diff(ordered) > 1) + 1
    return [(int(part[0]), int(part[-1])) for part in np.split(ordered, cuts)]


def audit_resamples(
    splits: Iterable,
    date_column: Optional[str] = None,
    target_horizon: int = 0,
    *,
    scheme: Optional[str] = None,
    group_column: Optional[str] = None,
) -> ResampleAudit:
    """Audit resampling folds for look-ahead and overlap leakage.

    Args:
        splits: Iterable of ``RSplit`` (a ``TimeSeriesCV``, ``SlidingResamples``,
            ``WalkForwardCV``, ``PurgedCV``, ``CombinatorialPurgedCV``, ``VFoldCV``,
            ``ValidationSet``, ``ManualRSet``, or a plain list).
        date_column: Date column used for ordering checks. Required for the
            forward-scheme date checks; without it only row-overlap and
            positional checks run.
        target_horizon: Rows spanned by the label (forecast horizon). The nearest
            training row must be at least this many rows from the assessment
            block, otherwise ``insufficient_gap`` is reported.
        scheme: ``"forward"`` (assess strictly after train), ``"blocked"``
            (purged/embargoed K-fold), ``"random"`` or ``"grouped"``. Inferred
            from the object type when omitted; pass it explicitly for a plain list.
        group_column: Column holding group ids. Used by ``"grouped"`` (group must
            not be in both sets) and ``"forward"`` (unseen-group note).

    Returns:
        :class:`ResampleAudit` with ``.ok``, ``.findings``, ``.to_dataframe()``.
    """
    if scheme is None:
        scheme = _infer_scheme(splits)
    if scheme not in _SCHEMES:
        raise ValueError(f"scheme must be one of {_SCHEMES}, got {scheme!r}")
    if not isinstance(target_horizon, (int, np.integer)) or target_horizon < 0:
        raise ValueError(f"target_horizon must be a non-negative integer, got {target_horizon!r}")

    folds = list(splits)
    audit = ResampleAudit(scheme=scheme, n_folds=len(folds))
    if not folds:
        audit.findings.append(
            AuditFinding("error", "no_folds", None, "The resampling object contains no folds.")
        )
        return audit

    def add(sev, code, fold, msg):
        audit.findings.append(AuditFinding(sev, code, fold, msg))

    prev_test_start = None
    dates_checked = False
    for rs in folds:
        sp = rs.split
        fid = str(sp.id)
        data = sp.data
        in_id = np.asarray(sp.in_id, dtype=int)
        out_id = np.asarray(sp.out_id, dtype=int)

        if len(in_id) == 0:
            add("error", "empty_train", fid, "The analysis (training) set is empty.")
        if len(out_id) == 0:
            add("error", "empty_test", fid, "The assessment (test) set is empty.")
        if len(in_id) == 0 or len(out_id) == 0:
            continue

        both = np.intersect1d(in_id, out_id)
        if len(both):
            add(
                "error",
                "train_test_overlap",
                fid,
                f"{len(both)} row(s) are in both the training and test sets.",
            )

        if date_column is not None:
            if date_column not in data.columns:
                raise ValueError(
                    f"date_column '{date_column}' not found. Available: {list(data.columns)}"
                )
            if not dates_checked:
                dates_checked = True
                vals = data[date_column].to_numpy()
                if len(vals) > 1 and not bool(np.all(vals[:-1] <= vals[1:])):
                    add(
                        "error",
                        "unsorted_dates",
                        None,
                        f"'{date_column}' is not ascending; sort the data before resampling.",
                    )

        test_start, test_end = int(out_id.min()), int(out_id.max())
        if scheme == "forward":
            train_end = int(in_id.max())
            if date_column is not None:
                d = data[date_column]
                if d.iloc[train_end] >= d.iloc[test_start]:
                    add(
                        "error",
                        "test_not_after_train",
                        fid,
                        f"Test window starts at {d.iloc[test_start]} but training runs to "
                        f"{d.iloc[train_end]}.",
                    )
            elif train_end >= test_start:
                add(
                    "error",
                    "test_not_after_train",
                    fid,
                    "Test rows are not all after the last training row.",
                )
            gap = test_start - train_end - 1
            if target_horizon and gap < target_horizon:
                add(
                    "warning",
                    "insufficient_gap",
                    fid,
                    f"Only {max(gap, 0)} row(s) between training and test; a label spanning "
                    f"{target_horizon} row(s) overlaps the test window.",
                )
            if prev_test_start is not None and test_start < prev_test_start:
                add(
                    "warning",
                    "non_monotonic_folds",
                    fid,
                    "This fold assesses earlier data than the previous fold.",
                )
            prev_test_start = test_start
            if group_column is not None and group_column in data.columns:
                unseen = set(data[group_column].iloc[out_id]) - set(data[group_column].iloc[in_id])
                if unseen:
                    add(
                        "info",
                        "unseen_group",
                        fid,
                        f"{len(unseen)} group(s) are assessed but absent from training.",
                    )
        elif scheme == "blocked" and target_horizon:
            for lo, hi in _contiguous_runs(out_id):
                before = in_id[in_id < lo]
                after = in_id[in_id > hi]
                if len(before) and lo - int(before.max()) - 1 < target_horizon:
                    add(
                        "warning",
                        "insufficient_gap",
                        fid,
                        f"Fewer than {target_horizon} row(s) purged before the test block.",
                    )
                if len(after) and int(after.min()) - hi - 1 < target_horizon:
                    add(
                        "warning",
                        "insufficient_gap",
                        fid,
                        f"Fewer than {target_horizon} row(s) embargoed after the test block.",
                    )
        elif scheme == "grouped":
            if group_column is None or group_column not in data.columns:
                raise ValueError("scheme='grouped' requires group_column present in the data")
            shared = set(data[group_column].iloc[in_id]) & set(data[group_column].iloc[out_id])
            if shared:
                add(
                    "error",
                    "group_leakage",
                    fid,
                    f"{len(shared)} group(s) appear in both training and test.",
                )
    return audit
