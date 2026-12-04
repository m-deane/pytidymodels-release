"""Two-stage feature selection: run selector A, then selector B on the remainder."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


from py_recipes.selected_features import features_from_step


def _selected_from_step(step: Any) -> Optional[List[str]]:
    return features_from_step(step)


@dataclass
class StepSelectTwoStage:
    """Run ``first`` then ``second`` as a named two-stage selection pipeline.

    Each stage must be a recipe step instance that implements ``prep``/``bake``.
    After stage 1 bakes, stage 2 is prepped and baked on the remaining columns.
    The union of non-dropped identity columns plus stage-2 survivors is kept.

    Parameters
    ----------
    first, second : recipe step instances
        Typically ``StepSelectVif`` then ``StepSelectLasso`` (or similar).
    skip : bool
        Skip this step during prep/bake.
    id : str, optional
        Unique identifier.
    """

    is_supervised = True

    first: Any
    second: Any
    skip: bool = False
    id: Optional[str] = None
    _first_prepared: Any = field(default=None, init=False, repr=False)
    _second_prepared: Any = field(default=None, init=False, repr=False)
    _selected_features: Optional[List[str]] = field(default=None, init=False, repr=False)
    _is_prepared: bool = field(default=False, init=False, repr=False)

    def prep(self, data: pd.DataFrame, training: bool = True):
        if self.skip or not training:
            return self
        first_p = self.first.prep(data, training=True)
        mid = first_p.bake(data)
        second_p = self.second.prep(mid, training=True)
        out = second_p.bake(mid)
        selected = _selected_from_step(second_p)
        if selected is None:
            selected = [c for c in out.columns if c in data.columns]
        self._first_prepared = first_p
        self._second_prepared = second_p
        self._selected_features = list(selected)
        self._is_prepared = True
        return self

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        if self.skip or not self._is_prepared:
            return data
        mid = self._first_prepared.bake(data)
        return self._second_prepared.bake(mid)

    @property
    def selected_features_(self) -> List[str]:
        return list(self._selected_features or [])
