"""Manual resamples built from explicit analysis and assessment indices.

Mirrors rsample ``make_splits()`` and ``manual_rset()``. Indices are 0-based
positional ``iloc`` indices into ``data`` (this library's ``Split.in_id`` /
``out_id`` convention). rsample's documented examples are 1-based; pass the
Python positions of those same rows.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Union

import numpy as np
import pandas as pd

from py_rsample.split import RSplit, Split


@dataclass(eq=False)
class ManualRSet:
    """rset built from caller-supplied splits.

    Iterable of :class:`~py_rsample.split.RSplit`, so ``fit_resamples`` and the
    tune functions accept it the same way they accept ``vfold_cv``.
    """

    splits: list
    ids: list

    def __iter__(self):
        return iter(self.splits)

    def __len__(self) -> int:
        return len(self.splits)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            return ManualRSet(splits=self.splits[idx], ids=self.ids[idx])
        return self.splits[idx]

    def __repr__(self) -> str:
        preview = ", ".join(repr(split_id) for split_id in self.ids[:3])
        if len(self.ids) > 3:
            preview = f"{preview}, ... ({len(self.ids)} splits)"
        return f"ManualRSet([{preview}])"


def make_splits(
    x: Union[Mapping[str, Sequence], pd.DataFrame],
    data: Optional[pd.DataFrame] = None,
    assessment: Optional[pd.DataFrame] = None,
    split_class: Optional[str] = None,
) -> RSplit:
    """Build one rsplit from indices or from analysis and assessment frames.

    Two forms, matching ``rsample::make_splits``:

    * Mapping form: ``make_splits({"analysis": [...], "assessment": [...]}, data)``.
      Indices are 0-based positions. They are sorted, so ``analysis()`` returns
      rows in ascending position (rsample sorts ``in_id`` / ``out_id``).
    * Frame form: ``make_splits(analysis_frame, assessment=assessment_frame)``.
      The split's data is the two frames stacked. The analysis set must contain
      at least one row. The assessment frame may be empty. Column names and
      order must match.

    Analysis and assessment positions must be disjoint. Overlap is an
    ``audit_resamples`` error, so it is rejected here.

    Args:
        x: Index mapping, or the analysis data frame.
        data: Source frame for the mapping form.
        assessment: Assessment frame for the data-frame form.
        split_class: Optional class name stored on ``extra_class`` (rsample's
            ``class`` argument).

    Returns:
        :class:`~py_rsample.split.RSplit`.
    """
    if isinstance(x, pd.DataFrame):
        if data is not None:
            raise TypeError(
                "data= is the source frame for the index form. "
                "For two frames, pass the assessment frame as assessment=."
            )
        return _make_splits_frames(x, assessment, split_class)
    if isinstance(x, Mapping):
        if assessment is not None:
            raise TypeError("assessment= is only used when x is the analysis data frame.")
        if data is None:
            raise TypeError("make_splits() index form requires data=.")
        return _make_splits_indices(x, data, split_class)
    raise TypeError(
        "make_splits() expects a mapping with keys 'analysis' and 'assessment', "
        f"or an analysis DataFrame. Got {type(x).__name__}."
    )


def manual_rset(splits, ids) -> ManualRSet:
    """Collect rsplit objects into an rset with one id per split.

    Args:
        splits: Sequence of :class:`~py_rsample.split.RSplit` (usually from
            ``make_splits``). A bare split is not accepted.
        ids: Sequence of ids, the same length as ``splits``. A single string is
            not recycled.

    Returns:
        :class:`ManualRSet`. Each split's id is set to the corresponding entry.
    """
    if isinstance(splits, RSplit):
        raise TypeError("splits must be a list of rsplit objects, not a single split.")
    if isinstance(ids, str):
        raise TypeError("ids must be a sequence of strings, not a single string.")
    try:
        split_list = list(splits)
    except TypeError as exc:
        raise TypeError("splits must be a list of rsplit objects.") from exc
    try:
        id_list = [str(split_id) for split_id in ids]
    except TypeError as exc:
        raise TypeError("ids must be a sequence of id values.") from exc
    if len(split_list) != len(id_list):
        raise ValueError(
            f"ids must have the same length as splits ({len(split_list)}), got {len(id_list)}."
        )
    rebuilt = []
    for split, split_id in zip(split_list, id_list):
        if not isinstance(split, RSplit):
            raise TypeError(
                "splits must be a list of rsplit objects from make_splits(); "
                f"got {type(split).__name__}."
            )
        inner = split.split
        stamped = Split(data=inner.data, in_id=inner.in_id, out_id=inner.out_id, id=split_id)
        created = type(split)(
            stamped,
            extra_class=split.extra_class,
            rsplit_class=getattr(split, "rsplit_class", None),
            split_args=None if split.split_args is None else dict(split.split_args),
        )
        rebuilt.append(created)
    return ManualRSet(splits=rebuilt, ids=id_list)


def _make_splits_indices(
    indices: Mapping[str, Sequence], data: pd.DataFrame, split_class: Optional[str]
) -> RSplit:
    if not isinstance(data, pd.DataFrame):
        raise TypeError(f"data must be a DataFrame, got {type(data).__name__}.")
    if "analysis" not in indices or "assessment" not in indices:
        raise ValueError("Index mapping must contain 'analysis' and 'assessment' keys.")
    n = len(data)
    in_id = _as_positions(indices["analysis"], n, "analysis")
    out_id = _as_positions(indices["assessment"], n, "assessment")
    overlap = np.intersect1d(in_id, out_id)
    if len(overlap):
        raise ValueError(
            f"{len(overlap)} index(es) appear in both analysis and assessment: "
            f"{overlap.tolist()}."
        )
    return _finish(data, in_id, out_id, split_class)


def _make_splits_frames(
    analysis: pd.DataFrame, assessment: Optional[pd.DataFrame], split_class: Optional[str]
) -> RSplit:
    if assessment is None:
        raise TypeError("make_splits(analysis_frame) requires assessment=.")
    if not isinstance(assessment, pd.DataFrame):
        raise TypeError(f"assessment must be a DataFrame, got {type(assessment).__name__}.")
    if len(analysis) == 0:
        raise ValueError("The analysis set must contain at least one row.")
    if list(analysis.columns) != list(assessment.columns):
        raise ValueError("The analysis and assessment sets must have the same columns.")
    in_id = np.arange(len(analysis), dtype=int)
    if len(assessment) == 0:
        out_id = np.array([], dtype=int)
        combined = analysis.reset_index(drop=True)
    else:
        out_id = np.arange(len(analysis), len(analysis) + len(assessment), dtype=int)
        combined = pd.concat([analysis, assessment], ignore_index=True)
    return _finish(combined, in_id, out_id, split_class)


def _as_positions(indices: Sequence, n: int, role: str) -> np.ndarray:
    if indices is None:
        raise ValueError(f"{role} indices are missing.")
    try:
        values = np.asarray(list(indices))
    except TypeError as exc:
        raise TypeError(f"{role} indices must be a sequence of integers.") from exc
    if values.size == 0:
        return np.array([], dtype=int)
    if values.dtype.kind == "f":
        if not np.all(values == np.floor(values)):
            raise ValueError(f"{role} indices must be integers.")
        values = values.astype(int)
    elif values.dtype.kind == "b":
        raise ValueError(f"{role} indices must be integers.")
    elif values.dtype.kind != "i":
        raise ValueError(f"{role} indices must be integers.")
    flat = np.ravel(values).astype(int, copy=False)
    if np.any(flat < 0) or np.any(flat >= n):
        upper = n - 1
        raise ValueError(
            f"Illegal {role} index: positions must be in [0, {upper}] (0-based iloc into data)."
        )
    if len(np.unique(flat)) != len(flat):
        raise ValueError(f"{role} indices contain duplicates.")
    return np.sort(flat)


def _finish(
    data: pd.DataFrame, in_id: np.ndarray, out_id: np.ndarray, split_class: Optional[str]
) -> RSplit:
    if split_class is not None and not isinstance(split_class, str):
        raise TypeError("split_class must be a string or None.")
    return RSplit(
        Split(data=data, in_id=in_id, out_id=out_id, id="Split1"),
        extra_class=split_class,
    )
