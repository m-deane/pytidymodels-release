"""Optional MLflow logging for dashboard jobs (requires the [mlflow] extra)."""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional

from api.validation import validate_safe_id

router = APIRouter()


class MLflowLogRequest(BaseModel):
    job_id: str
    experiment: str = "py-tidymodels-dashboard"


@router.post("/log-job")
async def log_job_to_mlflow(request: MLflowLogRequest):
    """Log a completed dashboard job's stats DataFrame to MLflow."""
    try:
        import mlflow
    except ImportError as exc:
        raise HTTPException(
            status_code=501,
            detail="mlflow is not installed. pip install -e '.[mlflow]'",
        ) from exc

    from api.routes.results import _load_results

    job_id = validate_safe_id(request.job_id, "job_id")
    results = _load_results(job_id)
    stats = results.get("stats") or []
    mlflow.set_experiment(request.experiment)
    with mlflow.start_run(run_name=job_id) as run:
        for row in stats:
            if not isinstance(row, dict):
                continue
            name = str(row.get("metric", "metric"))
            split = str(row.get("split") or "")
            key = f"{name}_{split}" if split else name
            val = row.get("value", row.get("mean"))
            if val is None:
                continue
            try:
                mlflow.log_metric(key, float(val))
            except (TypeError, ValueError):
                continue
        return {"status": "logged", "run_id": run.info.run_id, "job_id": job_id}
