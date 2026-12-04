"""
Metrics API Routes

Provides endpoints for querying available metrics and their metadata.
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel
from typing import List, Optional

from services.metric_registry import (
    get_all_metrics,
    get_metric_info,
    get_valid_metric_names,
    validate_metrics,
)

router = APIRouter()


@router.get("/")
async def list_metrics(
    category: Optional[str] = Query(None, description="Filter by category: regression, classification, time_series, probabilistic, diagnostic"),
):
    """List all available metrics with metadata."""
    metrics = get_all_metrics()
    if category:
        metrics = [m for m in metrics if m["category"] == category]
    return {"metrics": metrics, "count": len(metrics)}


@router.get("/names")
async def list_metric_names():
    """List all valid canonical metric names."""
    return {"names": get_valid_metric_names()}


def _validate_names(name_list: List[str]) -> dict:
    """Shared validation logic for GET and POST endpoints."""
    valid, errors = validate_metrics(name_list)
    return {"valid": valid, "errors": errors}


@router.get("/validate")
async def validate_metric_names_get(
    names: str = Query(..., description="Comma-separated metric names to validate"),
):
    """Validate metric names via GET query parameters."""
    name_list = [n.strip() for n in names.split(",")]
    return _validate_names(name_list)


class MetricValidateRequest(BaseModel):
    names: List[str]


@router.post("/validate")
async def validate_metric_names_post(body: MetricValidateRequest):
    """Validate metric names via POST JSON body."""
    return _validate_names(body.names)


@router.get("/{metric_name}")
async def get_metric(metric_name: str):
    """Get metadata for a specific metric by name or alias."""
    info = get_metric_info(metric_name)
    if not info:
        return {"error": f"Unknown metric: {metric_name}", "valid_names": get_valid_metric_names()}
    return info.to_dict()
