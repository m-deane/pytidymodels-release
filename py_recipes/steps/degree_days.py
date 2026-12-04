"""Heating / cooling degree days with a base-temperature search and a kink test."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def _r2_and_ssr(y: np.ndarray, D: np.ndarray):
    beta, *_ = np.linalg.lstsq(D, y, rcond=None)
    r = y - D @ beta
    ssr = float(r @ r)
    sst = float(((y - y.mean()) ** 2).sum())
    return 1.0 - ssr / sst, ssr


def _hinge(t: np.ndarray, base: float, kind: str) -> np.ndarray:
    return np.maximum(base - t, 0.0) if kind == "hdd" else np.maximum(t - base, 0.0)


def degree_day_diagnostics(
    temperature,
    y,
    kind: str = "hdd",
    base: Optional[float] = None,
    base_grid: Optional[Sequence[float]] = None,
    alpha: float = 0.05,
) -> Dict[str, Any]:
    """Pick the base temperature by fit and test whether a hinge beats linear temperature.

    ``r2_linear`` is the R2 of ``y ~ T``; ``r2_degree_day`` that of ``y ~ DD(base)``.
    The kink test is the nested F-test of adding the hinge to ``y ~ T`` at the chosen
    base. Because the base is searched, its p-value is optimistic; ``kink_supported``
    requires the p-value below ``alpha`` AND the hinge-only model not losing to linear.
    """
    if kind not in ("hdd", "cdd"):
        raise ValueError("kind must be 'hdd' or 'cdd'")
    t = np.asarray(temperature, dtype=float)
    yy = np.asarray(y, dtype=float)
    ok = ~(np.isnan(t) | np.isnan(yy))
    t, yy = t[ok], yy[ok]
    ones = np.ones_like(t)
    r2_lin, ssr_lin = _r2_and_ssr(yy, np.column_stack([ones, t]))
    searched = base is None
    if searched:
        grid = (
            np.asarray(base_grid, dtype=float)
            if base_grid is not None
            else np.linspace(*np.quantile(t, [0.1, 0.9]), 31)
        )
        fits = [_r2_and_ssr(yy, np.column_stack([ones, _hinge(t, b, kind)]))[0] for b in grid]
        base = float(grid[int(np.argmax(fits))])
    r2_dd, _ = _r2_and_ssr(yy, np.column_stack([ones, _hinge(t, base, kind)]))
    _, ssr_both = _r2_and_ssr(yy, np.column_stack([ones, t, _hinge(t, base, kind)]))
    df2 = len(yy) - 3
    if ssr_both <= 0 or ssr_lin - ssr_both <= 1e-12 * ssr_lin or df2 <= 0:
        f, p = 0.0, 1.0
    else:
        f = (ssr_lin - ssr_both) / (ssr_both / df2)
        p = float(stats.f.sf(f, 1, df2))
    return {
        "kind": kind,
        "base": base,
        "base_searched": searched,
        "r2_linear": r2_lin,
        "r2_degree_day": r2_dd,
        "kink_f": float(f),
        "kink_pvalue": p,
        "kink_supported": bool(p < alpha and r2_dd >= r2_lin),
    }


@dataclass
class StepDegreeDays:
    """Add ``<temp>_hdd`` / ``<temp>_cdd`` using a base chosen by fit on the training data.

    Supervised (the base search reads the outcome). ``base`` fixes the base and skips the
    search. The kink test result is kept in ``prepared.diagnostics`` and is NOT used to
    suppress the column: the step reports honestly whether a hinge beats linear
    temperature and leaves the decision to the user.
    """

    temperature_column: str = "temperature"
    kind: str = "hdd"
    base: Optional[float] = None
    base_grid: Optional[Sequence[float]] = None
    outcome: Optional[str] = None
    alpha: float = 0.05
    suffix: Optional[str] = None
    skip: bool = False
    id: Optional[str] = None
    is_supervised: bool = True

    def needs_outcome_for_prep(self) -> bool:
        """Only the base-temperature search reads the outcome; a fixed ``base`` does not."""
        return self.base is None

    def prep(self, data: pd.DataFrame, training: bool = True) -> "PreparedStepDegreeDays":
        col = self.temperature_column
        if col not in data.columns:
            raise ValueError(f"temperature_column {col!r} not in data")
        y_name = self.outcome
        if y_name is None:
            rec = getattr(data, "_recipe_outcome", None)
            # A multi-outcome formula arrives as "y1 + y2"; split it into column names.
            parts = {p.strip() for p in rec.split("+") if p.strip()} if rec else set()
            names = [n for n in sorted(parts) if n in data.columns]
            y_name = names[0] if names else None
        if self.base is None and y_name is None:
            raise ValueError("base search needs the outcome: pass outcome= or set base=")
        diag = (
            degree_day_diagnostics(
                data[col].to_numpy(float),
                data[y_name].to_numpy(float) if y_name else data[col].to_numpy(float),
                kind=self.kind,
                base=self.base,
                base_grid=self.base_grid,
                alpha=self.alpha,
            )
            if y_name
            else {"kind": self.kind, "base": float(self.base), "base_searched": False}
        )
        return PreparedStepDegreeDays(
            col, self.kind, diag["base"], self.suffix or f"_{self.kind}", diag
        )


@dataclass
class PreparedStepDegreeDays:
    temperature_column: str
    kind: str
    base: float
    suffix: str
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    is_supervised: bool = True

    def bake(self, data: pd.DataFrame) -> pd.DataFrame:
        out = data.copy()
        t = pd.to_numeric(out[self.temperature_column], errors="coerce").to_numpy(float)
        out[f"{self.temperature_column}{self.suffix}"] = _hinge(t, self.base, self.kind)
        return out
