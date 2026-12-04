"""
Nested (outer x inner) resampling designs.

``nested_resamples`` builds an outer rset on a frame, then one inner rset on the
analysis set of every outer split. Inner indices are remapped onto the rows of
the parent frame, so every ``Split`` in the design points into the same
``data``. The design is checked for leaks before it is returned: no inner row
may sit in its outer assessment set, analysis and assessment rows must not
overlap, ids must be unique, and time-series levels must keep assessment dates
after analysis dates.

This is nested cross-validation (tuning on the inner level, estimation on the
outer level). It is not ``time_series_nested_cv``, which builds one
single-level time-series CV per group.

R reference: tidymodels/nestedtune ``nested_resamples()`` and ``check_nested()``.
"""

from __future__ import annotations

import copy
import dataclasses
import warnings
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from py_rsample.audit import AuditFinding, ResampleAudit, audit_resamples
from py_rsample.sliding import SlidingResamples
from py_rsample.split import RSplit, Split
from py_rsample.time_series_cv import TimeSeriesCV
from py_rsample.vfold_cv import VFoldCV

_VALIDATE_MODES = ("raise", "warn", "off")
_MIN_INNER_SPLITS = 2


class NestedDesignError(ValueError):
    """Raised when a nested resampling design is unsafe or cannot be built.

    ``findings`` holds ``(code, offender, detail)`` tuples for every failing check.
    """

    def __init__(self, message: str, findings: Optional[List[Tuple[str, str, str]]] = None):
        super().__init__(message)
        self.findings = list(findings or [])


@dataclass(frozen=True)
class _Finding:
    code: str
    offender: str  # "Slice001" (outer) or "(Slice001, Slice002)" (outer, inner); "" = design-wide
    detail: str


_CODE_TITLES = {
    "duplicate_index_labels": "the parent frame has duplicate index labels",
    "duplicate_outer_ids": "outer split ids are not unique",
    "outer_index_shape": "outer split indices are malformed",
    "outer_overlap": "outer analysis and assessment rows overlap",
    "outer_ts_order": "outer assessment dates do not follow analysis dates",
    "inner_index_shape": "inner split indices are malformed",
    "inner_containment": "inner rows fall outside the outer analysis set",
    "inner_overlap": "inner analysis and assessment rows overlap",
    "duplicate_inner_ids": "inner split ids are not unique within an outer split",
    "inner_too_few_splits": f"an inner rset has fewer than {_MIN_INNER_SPLITS} splits",
    "inner_ts_order": "inner assessment dates do not follow analysis dates",
}


# ---------------------------------------------------------------------------
# Public object
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NestedResamples:
    """An outer rset plus one inner rset per outer split, all indexed on ``data``.

    Attributes:
        data: The parent frame. Every ``in_id``/``out_id`` in ``outer`` and
            ``inner`` is a row position in this frame.
        outer: The outer rset (``TimeSeriesCV``, ``SlidingResamples`` or ``VFoldCV``).
        inner: One inner rset per outer split, in outer order, with indices
            remapped onto ``data``. Each keeps the type its constructor returned.
        outer_ids: Split ids of the outer splits, in order.
        inside_spec: ``{"constructor": name, "kwargs": dict}`` used for every inner rset.
        date_column: Date column used for the time-series ordering check, if any.
    """

    data: pd.DataFrame
    outer: Any
    inner: List[Any]
    outer_ids: List[str]
    inside_spec: Dict[str, Any]
    date_column: Optional[str] = None

    def __len__(self) -> int:
        return len(self.outer_ids)

    def __iter__(self) -> Iterator[Tuple[RSplit, Any]]:
        """Yield ``(outer_split, inner_rset)`` pairs in outer order."""
        return iter(zip(list(self.outer), self.inner))

    def inner_for(self, outer_id: str) -> Any:
        """Return the inner rset built on the outer split ``outer_id``."""
        for oid, inner in zip(self.outer_ids, self.inner):
            if oid == outer_id:
                return inner
        raise KeyError(f"No outer split with id {outer_id!r}. Available: {self.outer_ids}")

    def describe(self) -> pd.DataFrame:
        """One row per ``(outer_id, inner_id)`` with parent-row counts and date ranges.

        Columns: ``outer_id``, ``inner_id``, ``n_outer_analysis``, ``n_outer_assess``,
        ``n_analysis``, ``n_assess`` and, when a date column is known (``date_column``
        or the first datetime column), ``analysis_start``/``analysis_end``/
        ``assess_start``/``assess_end`` of the inner split.
        """
        dc = self.date_column or _first_datetime_column(self.data)
        dates = self.data[dc].to_numpy() if dc is not None else None
        rows = []
        for outer_split, inner in self:
            osp = outer_split.split
            for rs in inner:
                sp = rs.split
                row = {
                    "outer_id": str(osp.id),
                    "inner_id": str(sp.id),
                    "n_outer_analysis": len(osp.in_id),
                    "n_outer_assess": len(osp.out_id),
                    "n_analysis": len(sp.in_id),
                    "n_assess": len(sp.out_id),
                }
                if dates is not None:
                    in_d = dates[np.asarray(sp.in_id, dtype=np.int64)]
                    out_d = dates[np.asarray(sp.out_id, dtype=np.int64)]
                    row["analysis_start"] = pd.Timestamp(in_d.min()) if len(in_d) else pd.NaT
                    row["analysis_end"] = pd.Timestamp(in_d.max()) if len(in_d) else pd.NaT
                    row["assess_start"] = pd.Timestamp(out_d.min()) if len(out_d) else pd.NaT
                    row["assess_end"] = pd.Timestamp(out_d.max()) if len(out_d) else pd.NaT
                rows.append(row)
        cols = [
            "outer_id",
            "inner_id",
            "n_outer_analysis",
            "n_outer_assess",
            "n_analysis",
            "n_assess",
        ]
        if dates is not None:
            cols += ["analysis_start", "analysis_end", "assess_start", "assess_end"]
        return pd.DataFrame(rows, columns=cols)

    def check(
        self,
        validate: Literal["raise", "warn", "off"] = "raise",
        date_column: Optional[str] = None,
    ) -> "NestedResamples":
        """Run every nested-design check on this object.

        ``"raise"`` raises :class:`NestedDesignError` naming every offending
        ``(outer_id, inner_id)``; ``"warn"`` emits one ``UserWarning`` per failing
        check; ``"off"`` does nothing. Returns ``self``.
        """
        _check_mode(validate)
        dc = date_column if date_column is not None else self.date_column
        _check_date_column(self.data, dc)
        _enforce(_all_findings(self, dc), validate)
        return self

    def audit(self, date_column: Optional[str] = None) -> ResampleAudit:
        """Audit the design without raising.

        Runs :func:`audit_resamples` on the outer level, then appends one
        error-level finding per nested-check offender (``fold`` is the outer id,
        or ``"outer_id/inner_id"`` for inner offenders).
        """
        dc = date_column if date_column is not None else self.date_column
        if dc is not None and dc not in self.data.columns:
            dc = None
        try:
            audit = audit_resamples(self.outer, date_column=dc)
        except Exception as exc:  # malformed outer indices; reported, never raised
            audit = ResampleAudit(scheme="forward", n_folds=len(self.outer_ids))
            audit.findings.append(
                AuditFinding("error", "outer_audit_failed", None, f"audit_resamples failed: {exc}")
            )
        for f in _all_findings(self, dc):
            fold = f.offender.strip("()").replace(", ", "/") or None
            audit.findings.append(AuditFinding("error", f.code, fold, f.detail))
        return audit


# ---------------------------------------------------------------------------
# Builder
# ---------------------------------------------------------------------------


def nested_resamples(
    data: pd.DataFrame,
    outside: Any,
    inside: Callable[..., Any],
    *,
    outside_args: Optional[dict] = None,
    inside_args: Optional[dict] = None,
    validate: Literal["raise", "warn", "off"] = "raise",
    date_column: Optional[str] = None,
) -> NestedResamples:
    """Build a nested (outer x inner) resampling design on ``data``.

    Args:
        data: The parent frame. Its index must have unique labels.
        outside: An rset already built on ``data`` (``TimeSeriesCV``,
            ``SlidingResamples`` from ``sliding_window``/``sliding_index``/
            ``sliding_period``, or ``VFoldCV``), or a constructor called as
            ``outside(data, **outside_args)``.
        inside: Constructor called as ``inside(training(outer_split), **inside_args)``
            for every outer split. It must return one of the supported rsets.
        outside_args: Keyword arguments for ``outside`` when it is a constructor.
        inside_args: Keyword arguments for ``inside``.
        validate: ``"raise"`` (default) raises :class:`NestedDesignError` on any
            failing check; ``"warn"`` emits one ``UserWarning`` per failing check
            (outer splits whose indices cannot be used, and inner splits whose
            indices cannot be remapped, are dropped); ``"off"`` skips reporting.
        date_column: Date column for the time-series ordering check
            (``max(date[in_id]) < min(date[out_id])`` on every time-series level).

    Returns:
        :class:`NestedResamples` whose inner indices point into ``data``.

    Raises:
        NestedDesignError: when a check fails under ``validate="raise"``, and
            always when the design cannot be built: an unsupported rset type, an
            outer rset built on another frame, or an inner rset built on a frame
            other than the outer analysis frame (for example after
            ``drop_na_target`` filtering; drop those rows before nesting).

    Pairing a time-series outer level with a ``vfold_cv`` inner level is allowed
    but warns: random inner folds put future rows into inner training.

    Example:
        >>> nr = nested_resamples(
        ...     df,
        ...     outside=time_series_cv,
        ...     outside_args=dict(date_column="date", initial=120, assess=20, slice_limit=3),
        ...     inside=time_series_cv,
        ...     inside_args=dict(date_column="date", initial=80, assess=10, slice_limit=4),
        ...     date_column="date",
        ... )
        >>> for outer_split, inner_rset in nr:
        ...     ...
    """
    _check_mode(validate)
    if not isinstance(data, pd.DataFrame):
        raise ValueError(f"data must be a DataFrame, got {type(data).__name__}")
    _check_date_column(data, date_column)
    if not callable(inside):
        raise TypeError(f"inside must be a callable rset constructor, got {type(inside).__name__}")
    outside_args = dict(outside_args or {})
    inside_args = dict(inside_args or {})

    # 1. Outer design
    if _design_kind(outside) is not None:
        if outside_args:
            raise ValueError("outside_args can only be used when outside is a constructor.")
        outer = outside
    elif callable(outside):
        outer = outside(data, **outside_args)
    else:
        raise TypeError(
            f"outside must be an rset or an rset constructor, got {type(outside).__name__}"
        )
    outer_kind = _require_supported(outer, "outer")
    outer_splits = list(outer)
    _require_same_frame([rs.split.data for rs in outer_splits], data, "outer")

    findings, bad_outer = _outer_findings(data, outer_splits, outer_kind, date_column)
    kept = [rs for i, rs in enumerate(outer_splits) if i not in bad_outer]
    if len(kept) != len(outer_splits):
        outer = _rebuild(outer, kept)

    # 2-3. Inner design per outer split, remapped onto parent rows
    inner_rsets: List[Any] = []
    inner_kinds: List[str] = []
    for rs in kept:
        osp = rs.split
        oid = str(osp.id)
        analysis = rs.training()
        try:
            inner_raw = inside(analysis, **inside_args)
        except NestedDesignError:
            raise
        except Exception as exc:
            raise NestedDesignError(
                f"inside constructor failed on outer split {oid} "
                f"({len(analysis)} analysis rows): {exc}"
            ) from exc
        inner_kinds.append(_require_supported(inner_raw, "inner", oid))
        inner_splits = list(inner_raw)
        _require_same_frame(
            [isp.split.data for isp in inner_splits], analysis, "inner", outer_id=oid
        )
        o_in = np.asarray(osp.in_id).astype(np.int64)
        remapped: List[RSplit] = []
        for isp in inner_splits:
            sp = isp.split
            label = f"({oid}, {sp.id})"
            problems = _shape_problems(sp.in_id, sp.out_id, len(analysis))
            if problems:
                findings.extend(_Finding("inner_index_shape", label, p) for p in problems)
                continue
            remapped.append(
                RSplit(
                    Split(
                        data=data,
                        in_id=o_in[np.asarray(sp.in_id, dtype=np.int64)],
                        out_id=o_in[np.asarray(sp.out_id, dtype=np.int64)],
                        id=sp.id,
                    )
                )
            )
        inner_rsets.append(_rebuild(inner_raw, remapped, data=data))

    if outer_kind == "ts" and "vfold" in inner_kinds:
        warnings.warn(
            "nested_resamples: the outer level is a time-series design but the inner level "
            "is vfold_cv. Random inner folds on a time-ordered analysis set put future rows "
            "into inner training, so inner tuning scores are optimistic. Use time_series_cv "
            "or a sliding_* design for the inner level.",
            UserWarning,
            stacklevel=2,
        )

    nr = NestedResamples(
        data=data,
        outer=outer,
        inner=inner_rsets,
        outer_ids=[str(rs.split.id) for rs in kept],
        inside_spec={
            "constructor": getattr(inside, "__name__", repr(inside)),
            "kwargs": inside_args,
        },
        date_column=date_column,
    )

    # 4. Checks that need parent coordinates
    findings.extend(_inner_findings(nr, date_column, check_shape=False))
    _enforce(findings, validate, stacklevel=3)
    return nr


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------


def _all_findings(nr: NestedResamples, date_column: Optional[str]) -> List[_Finding]:
    outer_splits = list(nr.outer)
    outer_kind = _design_kind(nr.outer)
    findings, _ = _outer_findings(nr.data, outer_splits, outer_kind, date_column)
    findings.extend(_inner_findings(nr, date_column, check_shape=True))
    return findings


def _outer_findings(
    data: pd.DataFrame,
    outer_splits: Sequence[RSplit],
    outer_kind: Optional[str],
    date_column: Optional[str],
) -> Tuple[List[_Finding], set]:
    findings: List[_Finding] = []
    n = len(data)

    if data.index.has_duplicates:
        dup = pd.unique(data.index[data.index.duplicated()])
        shown = ", ".join(repr(x) for x in dup[:10])
        more = f" and {len(dup) - 10} more" if len(dup) > 10 else ""
        findings.append(
            _Finding(
                "duplicate_index_labels",
                "",
                f"duplicated labels {shown}{more}; reset the index before nesting so rows "
                "can be joined back unambiguously",
            )
        )

    ids = [str(rs.split.id) for rs in outer_splits]
    for dup_id in _duplicates(ids):
        findings.append(
            _Finding("duplicate_outer_ids", dup_id, f"id used by {ids.count(dup_id)} outer splits")
        )

    bad: set = set()
    dates = _dates(data, date_column) if outer_kind == "ts" else None
    for i, rs in enumerate(outer_splits):
        sp = rs.split
        oid = str(sp.id)
        problems = _shape_problems(sp.in_id, sp.out_id, n)
        if problems:
            bad.add(i)
            findings.extend(_Finding("outer_index_shape", oid, p) for p in problems)
            continue
        in_id = np.asarray(sp.in_id, dtype=np.int64)
        out_id = np.asarray(sp.out_id, dtype=np.int64)
        both = np.intersect1d(in_id, out_id)
        if len(both):
            findings.append(
                _Finding(
                    "outer_overlap", oid, f"{len(both)} row(s) in both analysis and assessment"
                )
            )
        if dates is not None:
            msg = _order_problem(dates, in_id, out_id)
            if msg:
                findings.append(_Finding("outer_ts_order", oid, msg))
    return findings, bad


def _inner_findings(
    nr: NestedResamples, date_column: Optional[str], *, check_shape: bool
) -> List[_Finding]:
    findings: List[_Finding] = []
    n = len(nr.data)
    for outer_split, inner in nr:
        osp = outer_split.split
        oid = str(osp.id)
        if _shape_problems(osp.in_id, osp.out_id, n):
            continue  # already reported at the outer level
        o_in = np.asarray(osp.in_id, dtype=np.int64)
        o_out = np.asarray(osp.out_id, dtype=np.int64)
        inner_splits = list(inner)

        if len(inner_splits) < _MIN_INNER_SPLITS:
            findings.append(
                _Finding(
                    "inner_too_few_splits",
                    oid,
                    f"{len(inner_splits)} inner split(s); nested tuning needs at least "
                    f"{_MIN_INNER_SPLITS}",
                )
            )

        inner_ids = [str(rs.split.id) for rs in inner_splits]
        for dup_id in _duplicates(inner_ids):
            findings.append(
                _Finding(
                    "duplicate_inner_ids",
                    f"({oid}, {dup_id})",
                    f"id used by {inner_ids.count(dup_id)} inner splits",
                )
            )

        dates = _dates(nr.data, date_column) if _design_kind(inner) == "ts" else None
        for rs in inner_splits:
            sp = rs.split
            label = f"({oid}, {sp.id})"
            problems = _shape_problems(sp.in_id, sp.out_id, n)
            if problems:
                if check_shape:
                    findings.extend(_Finding("inner_index_shape", label, p) for p in problems)
                continue
            in_id = np.asarray(sp.in_id, dtype=np.int64)
            out_id = np.asarray(sp.out_id, dtype=np.int64)
            all_ids = np.concatenate([in_id, out_id])
            outside = np.unique(all_ids[~np.isin(all_ids, o_in)])
            if len(outside):
                n_assess = int(np.isin(outside, o_out).sum())
                findings.append(
                    _Finding(
                        "inner_containment",
                        label,
                        f"{len(outside)} row(s) not in the outer analysis set, {n_assess} of "
                        "them in the outer assessment set",
                    )
                )
            both = np.intersect1d(in_id, out_id)
            if len(both):
                findings.append(
                    _Finding(
                        "inner_overlap",
                        label,
                        f"{len(both)} row(s) in both analysis and assessment",
                    )
                )
            if dates is not None:
                msg = _order_problem(dates, in_id, out_id)
                if msg:
                    findings.append(_Finding("inner_ts_order", label, msg))
    return findings


def _enforce(findings: List[_Finding], mode: str, stacklevel: int = 3) -> None:
    if mode == "off" or not findings:
        return
    by_code: Dict[str, List[_Finding]] = {}
    for f in findings:
        by_code.setdefault(f.code, []).append(f)
    blocks = []
    for code, items in by_code.items():
        lines = [f"  {f.offender}: {f.detail}" if f.offender else f"  {f.detail}" for f in items]
        blocks.append(f"{code}: {_CODE_TITLES.get(code, code)}\n" + "\n".join(lines))
    if mode == "raise":
        raise NestedDesignError(
            "nested_resamples design refused:\n" + "\n".join(blocks),
            findings=[(f.code, f.offender, f.detail) for f in findings],
        )
    for block in blocks:
        warnings.warn(
            f"nested_resamples design check failed: {block}", UserWarning, stacklevel=stacklevel
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _check_mode(validate: str) -> None:
    if validate not in _VALIDATE_MODES:
        raise ValueError(f"validate must be one of {_VALIDATE_MODES}, got {validate!r}")


def _check_date_column(data: pd.DataFrame, date_column: Optional[str]) -> None:
    if date_column is not None and date_column not in data.columns:
        raise ValueError(f"date_column '{date_column}' not found. Available: {list(data.columns)}")


def _design_kind(rset: Any) -> Optional[str]:
    if isinstance(rset, (TimeSeriesCV, SlidingResamples)):
        return "ts"
    if isinstance(rset, VFoldCV):
        return "vfold"
    return None


def _require_supported(rset: Any, level: str, outer_id: Optional[str] = None) -> str:
    kind = _design_kind(rset)
    if kind is None:
        where = f" (outer split {outer_id})" if outer_id else ""
        raise NestedDesignError(
            f"unsupported {level} design{where}: {type(rset).__name__}. Supported: "
            "time_series_cv, sliding_window, sliding_index, sliding_period and vfold_cv."
        )
    return kind


def _same_frame(a: Any, b: pd.DataFrame) -> bool:
    if a is b:
        return True
    return (
        isinstance(a, pd.DataFrame)
        and a.shape == b.shape
        and a.index.equals(b.index)
        and a.columns.equals(b.columns)
        and a.equals(b)
    )


def _require_same_frame(
    frames: Sequence[Any], expected: pd.DataFrame, level: str, outer_id: Optional[str] = None
) -> None:
    seen: Dict[int, bool] = {}
    for frame in frames:
        key = id(frame)
        if key not in seen:
            seen[key] = _same_frame(frame, expected)
        if seen[key]:
            continue
        if level == "outer":
            raise NestedDesignError(
                "the outer rset was built on another frame; its indices cannot be remapped "
                "onto data. Build it on the same frame (or pass a constructor), and drop "
                "NaN-target rows before nesting rather than through drop_na_target."
            )
        raise NestedDesignError(
            f"the inner rset for outer split {outer_id} was not built on the outer analysis "
            "frame (rows were dropped or reordered, for example by drop_na_target), so its "
            "indices cannot be remapped. Drop those rows from data before nesting."
        )


def _shape_problems(in_id: Any, out_id: Any, n: int) -> List[str]:
    problems = []
    for role, ids in (("in_id", in_id), ("out_id", out_id)):
        msg = _index_problem(ids, n, role)
        if msg:
            problems.append(msg)
    return problems


def _index_problem(ids: Any, n: int, role: str) -> Optional[str]:
    try:
        arr = np.asarray(ids)
    except Exception as exc:  # pragma: no cover - exotic inputs
        return f"{role} cannot be read as an array ({exc})"
    if arr.ndim != 1:
        return f"{role} is not 1-D (shape {arr.shape})"
    if arr.size == 0:
        return f"{role} is empty"
    kind = arr.dtype.kind
    if kind == "f":
        if np.isnan(arr).any():
            return f"{role} contains NaN"
        return f"{role} has float dtype {arr.dtype}; expected integer row positions"
    if kind not in "iu":
        return f"{role} has dtype {arr.dtype}; expected integer row positions"
    lo, hi = int(arr.min()), int(arr.max())
    if lo < 0 or hi >= n:
        return f"{role} has positions outside [0, {n}) (min {lo}, max {hi})"
    return None


def _order_problem(dates: np.ndarray, in_id: np.ndarray, out_id: np.ndarray) -> Optional[str]:
    last_in = dates[in_id].max()
    first_out = dates[out_id].min()
    if not last_in < first_out:
        return (
            f"assessment starts at {pd.Timestamp(first_out)} but analysis runs to "
            f"{pd.Timestamp(last_in)}"
        )
    return None


def _dates(data: pd.DataFrame, date_column: Optional[str]) -> Optional[np.ndarray]:
    if date_column is None:
        return None
    return data[date_column].to_numpy()


def _first_datetime_column(data: pd.DataFrame) -> Optional[str]:
    for col in data.columns:
        if pd.api.types.is_datetime64_any_dtype(data[col]):
            return col
    return None


def _duplicates(ids: Sequence[str]) -> List[str]:
    seen, dups = set(), []
    for x in ids:
        if x in seen and x not in dups:
            dups.append(x)
        seen.add(x)
    return dups


def _rebuild(rset: Any, splits: List[RSplit], data: Optional[pd.DataFrame] = None) -> Any:
    """Copy of ``rset`` holding ``splits`` (and ``data`` when the type stores one)."""
    if isinstance(rset, VFoldCV):
        return dataclasses.replace(rset, splits=splits)
    if isinstance(rset, SlidingResamples):
        return SlidingResamples(splits, kind=rset.kind, params=dict(rset.params))
    new = copy.copy(rset)
    new.splits = splits
    if data is not None and hasattr(new, "data"):
        new.data = data
    return new


__all__ = ["NestedDesignError", "NestedResamples", "nested_resamples"]
