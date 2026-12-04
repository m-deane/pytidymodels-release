"""Back-transform helpers for log models: Duan smearing and an inverse-log step."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Union

import numpy as np
import pandas as pd

from py_recipes.selectors import resolve_step_columns


def smearing_factor(residuals) -> float:
    """Duan (1983) smearing factor ``mean(exp(e))`` for log-scale residuals ``e``.

    ``exp(mu) * smearing_factor(e)`` estimates the conditional MEAN on the
    original scale; plain ``exp(mu)`` estimates the conditional median.
    """
    e = np.asarray(residuals, dtype=float).ravel()
    e = e[~np.isnan(e)]
    if e.size == 0:
        raise ValueError("residuals are empty")
    return float(np.mean(np.exp(e)))


@dataclass
class StepInverseLog:
    """Back-transform log-scale columns: ``exp(x) * smearing - offset``.

    ``smearing`` is a float, or ``"duan"`` to estimate it at prep time from
    ``residual_column`` (log-scale residuals present in the TRAINING data).
    Output goes to ``<col><suffix>`` unless ``inplace=True``.
    """

    columns: Optional[Union[str, List[str]]] = None
    smearing: Union[float, str] = 1.0
    residual_column: Optional[str] = None
    offset: float = 0.0
    suffix: str = "_orig"
    inplace: bool = False
    skip: bool = False
    id: Optional[str] = None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepInverseLog":
        cols = resolve_step_columns(self.columns, data)
        if isinstance(self.smearing, str):
            if self.smearing != "duan":
                raise ValueError("smearing must be a float or 'duan'")
            if self.residual_column is None or self.residual_column not in data.columns:
                raise ValueError("smearing='duan' needs residual_column present in data")
            factor = smearing_factor(data[self.residual_column])
            cols = [c for c in cols if c != self.residual_column]
        else:
            factor = float(self.smearing)
        return PreparedStepInverseLog(
            columns=cols,
            factor=factor,
            offset=self.offset,
            suffix=self.suffix,
            inplace=self.inplace,
        )


@dataclass
class PreparedStepInverseLog:
    columns: List[str]
    factor: float
    offset: float
    suffix: str
    inplace: bool

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        for c in self.columns:
            if c in out.columns:
                vals = np.exp(pd.to_numeric(out[c], errors="coerce")) * self.factor - self.offset
                out[c if self.inplace else f"{c}{self.suffix}"] = vals
        return out
