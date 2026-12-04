"""POST /api/optimize — search decision variables on a stored fit.

The fitted object is never refit. Each candidate is scored with ``predict()``.
Constraint callables cannot be sent as JSON; only linear constraint dicts are
accepted.
"""

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.routes.whatif import (
    _is_time_series_model,
    _load_fitted_workflows,
    _select_workflow,
)
from py_optimize.optimize import optimize_inputs
from py_optimize.predict import is_nested
from py_optimize.result import python_scalar

router = APIRouter()


class OptimizeRequest(BaseModel):
    """Decision search against one stored workflow fit."""

    workflow_id: str = Field(..., description="Job id whose fitted workflows are stored")
    model_id: Optional[str] = Field(None, description="Workflow id, or the first fit when omitted")
    group_val: Optional[str] = Field(
        None,
        description="Group whose stored sub-model to score. Ignored unless that fit is nested.",
    )
    baseline: Dict[str, Any] = Field(..., description="One row of raw column values")
    decision_vars: Dict[str, Any] = Field(
        ...,
        description="Column to {low, high}, {type: integer, low, high}, or {type: categorical, levels}",
    )
    objective: str = "maximize"
    target: Optional[float] = None
    constraints: Optional[List[Dict[str, Any]]] = None
    fixed: Optional[Dict[str, Any]] = None
    method: str = "auto"
    n_starts: int = Field(8, ge=1, le=32)
    max_evals: int = Field(80, ge=1, le=400)
    seed: Optional[int] = None
    expected_signs: Optional[Dict[str, int]] = None


def _jsonable(value: Any) -> Any:
    """Turn numpy scalars inside a result dict into JSON builtins."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and value != value:
        return None
    return python_scalar(value)


@router.post("")
def run_optimize(request: OptimizeRequest) -> Dict[str, Any]:
    """Return the best feasible decision-variable assignment for a stored fit."""
    fitted = _load_fitted_workflows(request.workflow_id)
    _selected_id, wf_fit = _select_workflow(fitted, request.model_id, request.group_val)
    if _is_time_series_model(wf_fit):
        raise HTTPException(
            status_code=400,
            detail="Time-series models cannot be optimised from one feature row.",
        )
    group = request.group_val if is_nested(wf_fit) else None
    try:
        result = optimize_inputs(
            wf_fit,
            baseline=request.baseline,
            decision_vars=request.decision_vars,
            objective=request.objective,
            target=request.target,
            constraints=request.constraints,
            fixed=request.fixed,
            method=request.method,
            n_starts=request.n_starts,
            max_evals=request.max_evals,
            seed=request.seed,
            group=group,
            expected_signs=request.expected_signs,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    payload = result.to_dict()
    payload["model_id"] = request.model_id or _selected_id
    return _jsonable(payload)
