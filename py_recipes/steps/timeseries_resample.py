"""Temporal resample / frequency-aggregate recipe step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union

import pandas as pd

from py_recipes.selectors import all_numeric, resolve_step_columns


@dataclass
class StepTemporalResample:
    """Aggregate a regular series onto a coarser pandas offset (``rule``).

    ``bake`` replaces the frame (new row index at the coarser frequency), so
    the outcome must be aggregated with the predictors. Defaulting to
    ``all_numeric_predictors()`` dropped the target, after which
    ``Recipe.bake`` had no ``y`` and ``Workflow._prep_and_bake_with_outcome``
    reattached daily labels onto weekly rows by RangeIndex.
    """

    date_column: str = "date"
    rule: str = "W"
    agg: Union[str, Dict[str, str]] = "mean"
    columns: Optional[List[str]] = None
    group_by: Optional[Union[str, List[str]]] = None
    label: str = "right"
    closed: str = "right"
    # bake() replaces the frame; nested workflow fits must not split y off
    # and rejoin it by the post-resample RangeIndex.
    is_supervised: bool = True

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepTemporalResample":
        if self.date_column not in data.columns:
            raise ValueError(f"date_column {self.date_column!r} not in data")
        cols = resolve_step_columns(self.columns or all_numeric(), data)
        cols = [c for c in cols if c != self.date_column]
        outcome = getattr(data, "_recipe_outcome", None)
        if isinstance(outcome, str):
            # Imported here, not at module scope: tests load this leaf module
            # against a stubbed py_recipes.selectors that has no private helpers.
            from py_recipes.selectors import _outcome_name_set

            for name in _outcome_name_set(outcome):
                if name in data.columns and name not in cols:
                    cols.append(name)
        groups = self.group_by
        if isinstance(groups, str):
            groups = [groups]
        return PreparedStepTemporalResample(
            date_column=self.date_column,
            rule=self.rule,
            agg=self.agg,
            columns=cols,
            group_by=groups,
            label=self.label,
            closed=self.closed,
        )


@dataclass
class PreparedStepTemporalResample:
    date_column: str
    rule: str
    agg: Union[str, Dict[str, str]]
    columns: List[str]
    group_by: Optional[List[str]]
    label: str
    closed: str
    is_supervised: bool = True

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        frame = data.copy()
        frame[self.date_column] = pd.to_datetime(frame[self.date_column], errors="coerce")
        value_cols = [c for c in self.columns if c in frame.columns]
        keep_groups = [g for g in (self.group_by or []) if g in frame.columns]

        def _resample(part: pd.DataFrame) -> pd.DataFrame:
            indexed = part.set_index(self.date_column).sort_index()
            numeric = indexed[value_cols].apply(pd.to_numeric, errors="coerce")
            resampled = numeric.resample(self.rule, label=self.label, closed=self.closed).agg(
                self.agg
            )
            out = resampled.reset_index()
            for g in keep_groups:
                if g in part.columns and len(part):
                    out[g] = part[g].iloc[0]
            return out

        if keep_groups:
            pieces = [_resample(part) for _, part in frame.groupby(keep_groups, sort=False)]
            return pd.concat(pieces, ignore_index=True) if pieces else frame.iloc[0:0]
        return _resample(frame)
