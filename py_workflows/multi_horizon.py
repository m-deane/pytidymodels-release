"""Direct multi-horizon fits: one model per lead using ``step_lead``.

This is the thin Later-item helper for notebooks that want a model-per-h
instead of recursive one-step iteration. Global XGBoost across a panel is
``fit_global(..., group_col=)`` with ``boost_tree()`` — not a new model class.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, Optional

import pandas as pd

from ._formula_terms import formula_rhs

from py_parsnip import linear_reg
from py_recipes import Recipe
from py_workflows.workflow import Workflow


def fit_direct_multi_horizon(
    data: pd.DataFrame,
    outcome: str,
    horizons: Iterable[int],
    *,
    predictors: Optional[list] = None,
    model_spec: Any = None,
    date_col: str = "date",
) -> Dict[int, Any]:
    """Fit one workflow per horizon ``h`` with ``step_lead([outcome], leads=[h])``.

    Returns ``{h: WorkflowFit}``. Rows that cannot form the lead are dropped
    by ``step_naomit``.
    """
    spec = model_spec if model_spec is not None else linear_reg()
    pred_cols = predictors or [
        c
        for c in data.columns
        if c not in {outcome, date_col} and pd.api.types.is_numeric_dtype(data[c])
    ]
    rhs = formula_rhs(pred_cols) if pred_cols else "."
    fits: Dict[int, Any] = {}
    for h in horizons:
        rec = Recipe(f"{outcome} ~ {rhs}").step_lead([outcome], leads=[int(h)]).step_naomit()
        wf = Workflow().add_recipe(rec).add_model(spec)
        fits[int(h)] = wf.fit(data)
    return fits


def compose_direct_multi_horizon_forecast(
    fits: Dict[int, Any],
    new_data: pd.DataFrame,
    *,
    date_col: str = "date",
    type: str = "numeric",
) -> pd.DataFrame:
    """Stitch per-horizon ``WorkflowFit.predict()`` into one long frame.

    Returns columns ``horizon``, ``.pred``, and ``date`` when ``date_col`` is
    present on ``new_data``. Interval columns (``.pred_lower`` / ``.pred_upper``)
    are kept when the engine emits them.
    """
    parts = []
    for h, fit in sorted(fits.items(), key=lambda kv: int(kv[0])):
        pred = fit.predict(new_data, type=type)
        part = pred.copy() if isinstance(pred, pd.DataFrame) else pd.DataFrame({".pred": pred})
        if ".pred" not in part.columns:
            first = part.columns[0]
            part = part.rename(columns={first: ".pred"})
        part["horizon"] = int(h)
        if date_col in new_data.columns:
            dates = new_data[date_col].to_numpy()
            part[date_col] = dates[: len(part)]
        parts.append(part)
    if not parts:
        return pd.DataFrame(columns=[date_col, "horizon", ".pred"])
    return pd.concat(parts, ignore_index=True)
