"""Ragged-edge aggregation: aggregate an incomplete current period as of a date."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

import pandas as pd

from py_recipes.selectors import resolve_step_columns


@dataclass
class StepRaggedEdge:
    """Aggregate high-frequency rows to ``rule`` periods using only data up to ``as_of``.

    Complements ``step_temporal_resample`` (complete periods only): rows dated after
    ``as_of`` are dropped BEFORE aggregating (no future data), so the last period is
    built from the observations available so far. Adds ``<col>_n_obs`` and a
    ``is_partial`` flag (period ends after ``as_of``). ``as_of=None`` uses the latest
    date in the data. ``rule`` is a pandas Period frequency ("M", "Q", "W").
    """

    date_column: str = "date"
    rule: str = "M"
    as_of: Optional[Union[str, pd.Timestamp]] = None
    agg: Union[str, Dict[str, str]] = "mean"
    columns: Optional[Union[str, List[str]]] = None
    group_by: Optional[Union[str, List[str]]] = None
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepRaggedEdge":
        if self.date_column not in data.columns:
            raise ValueError(f"date_column {self.date_column!r} not in data")
        cols = [c for c in resolve_step_columns(self.columns, data) if c != self.date_column]
        groups = [self.group_by] if isinstance(self.group_by, str) else self.group_by
        return PreparedStepRaggedEdge(
            self.date_column, self.rule, self.as_of, self.agg, cols, groups or []
        )


@dataclass
class PreparedStepRaggedEdge:
    date_column: str
    rule: str
    as_of: Optional[Union[str, pd.Timestamp]]
    agg: Union[str, Dict[str, str]]
    columns: List[str]
    group_by: List[str]

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        frame = data.copy()
        frame[self.date_column] = pd.to_datetime(frame[self.date_column], errors="coerce")
        as_of = (
            pd.Timestamp(self.as_of) if self.as_of is not None else frame[self.date_column].max()
        )
        frame = frame[frame[self.date_column] <= as_of]
        cols = [c for c in self.columns if c in frame.columns]
        frame[cols] = frame[cols].apply(pd.to_numeric, errors="coerce")
        frame["__period"] = frame[self.date_column].dt.to_period(self.rule)
        keys = [g for g in self.group_by if g in frame.columns] + ["__period"]
        grouped = frame.groupby(keys, sort=True)
        res = grouped[cols].agg(self.agg)
        counts = grouped[cols].count().add_suffix("_n_obs")
        out = pd.concat([res, counts], axis=1).reset_index()
        out[self.date_column] = out["__period"].dt.start_time
        out["is_partial"] = (out["__period"].dt.end_time > as_of).astype(int)
        out = out.drop(columns="__period")
        lead = [self.date_column] + [g for g in self.group_by if g in out.columns]
        return out[lead + [c for c in out.columns if c not in lead]]
