"""Workflow-set templates from py_workflowsets.templates."""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from py_workflowsets.templates import list_templates, workflowset_from_template

router = APIRouter()


class TemplateSummary(BaseModel):
    id: str
    name: str
    description: str


class MaterializeRequest(BaseModel):
    template_id: str
    formula: str = "y ~ ."
    date_col: Optional[str] = None


class MaterializedModel(BaseModel):
    workflow_id: str
    model_type: str
    engine: Optional[str] = None


class MaterializeResponse(BaseModel):
    template_id: str
    description: str
    models: List[MaterializedModel]
    steps: List[str]
    skipped: List[str] = Field(default_factory=list)


def _step_names(workflow: Any) -> List[str]:
    preprocessor = getattr(workflow, "preprocessor", None)
    steps = getattr(preprocessor, "steps", None)
    if not steps:
        return []
    return [type(step).__name__ for step in steps]


def _model_row(workflow_id: str, workflow: Any) -> MaterializedModel:
    spec = getattr(workflow, "spec", None)
    return MaterializedModel(
        workflow_id=workflow_id,
        model_type=str(getattr(spec, "model_type", "unknown")),
        engine=getattr(spec, "engine", None),
    )


@router.get("", response_model=List[TemplateSummary])
async def get_templates() -> List[TemplateSummary]:
    """List the library workflow-set templates."""
    return [TemplateSummary(**item) for item in list_templates()]


@router.post("/materialize", response_model=MaterializeResponse)
async def materialize_template(request: MaterializeRequest) -> MaterializeResponse:
    """Build a template with workflowset_from_template and describe it.

    Apply in the studio still uses the static template config. This route
    reports which engines the installed environment actually kept.
    """
    catalogue: Dict[str, str] = {item["id"]: item["description"] for item in list_templates()}
    if request.template_id not in catalogue:
        raise HTTPException(
            status_code=400,
            detail="Unknown template_id {0!r}. Known templates: {1}".format(
                request.template_id, ", ".join(sorted(catalogue))
            ),
        )
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", UserWarning)
            workflow_set = workflowset_from_template(
                request.template_id,
                request.formula,
                date_column=request.date_col,
            )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    workflows = list(getattr(workflow_set, "workflows", {}).items())
    steps: List[str] = []
    models: List[MaterializedModel] = []
    for workflow_id, workflow in workflows:
        models.append(_model_row(str(workflow_id), workflow))
        if not steps:
            steps = _step_names(workflow)
    skipped = [str(item.message) for item in caught if "skipping" in str(item.message).lower()]
    return MaterializeResponse(
        template_id=request.template_id,
        description=catalogue[request.template_id],
        models=models,
        steps=steps,
        skipped=skipped,
    )
