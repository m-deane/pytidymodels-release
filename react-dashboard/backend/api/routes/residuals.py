"""
Residual-stage fitting for nested workflows (ultrareview FEAT-RESID).

Loads a persisted NestedWorkflowFit and calls ``fit_residuals`` with a
dashboard-selected residual model.
"""

from __future__ import annotations

import dataclasses
import logging
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from api.validation import validate_safe_id
from config import settings
from py_workflows import WorkflowFit
from services.fit_store import load_nested_fits

logger = logging.getLogger(__name__)
router = APIRouter()


def _sum_stage_correction(
    new_data: pd.DataFrame, stage_fits: List[Any], context: str
) -> Optional[pd.Series]:
    """Sum every residual-stage model's predicted correction for ``new_data``.

    Mirrors the "boosting interpretation" documented on
    ``NestedWorkflowFit.fit_residuals``: each stage predicts the residual
    left over by the stage before it, so the total correction to apply to
    the stage-1 (base) prediction is the sum of every stage's own
    prediction. Returns ``None`` (after emitting a ``RuntimeWarning``) when
    no stage could produce a row-aligned correction for ``new_data`` -- the
    caller must then leave the base prediction untouched rather than
    silently apply a partial/zero correction.
    """
    total: Optional[pd.Series] = None
    for i, stage_fit in enumerate(stage_fits):
        try:
            stage_pred = stage_fit.predict(new_data)
        except Exception as exc:
            warnings.warn(
                f"{context}: residual stage {i + 1}/{len(stage_fits)} could not "
                f"predict on the supplied data ({exc}); the served prediction "
                "will not reflect the fit_residuals() improvement for these rows.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        if ".pred" not in stage_pred.columns or len(stage_pred) != len(new_data):
            warnings.warn(
                f"{context}: residual stage {i + 1}/{len(stage_fits)} prediction "
                "shape/column mismatch; skipping this stage's correction.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        correction = stage_pred[".pred"].reset_index(drop=True)
        total = correction if total is None else total + correction
    return total


def _apply_stage_correction(
    result: pd.DataFrame, new_data: pd.DataFrame, stage_fits: List[Any], context: str
) -> pd.DataFrame:
    if not stage_fits:
        return result
    correction = _sum_stage_correction(new_data, stage_fits, context)
    if correction is None:
        return result
    result = result.copy()
    correction = correction.to_numpy()
    for col in result.columns:
        if col == ".pred" or col.startswith(".pred_"):
            result[col] = result[col].to_numpy() + correction
    return result


@dataclasses.dataclass
class _ResidualCorrectedWorkflowFit(WorkflowFit):
    """A ``WorkflowFit`` whose served predictions include a fit_residuals()
    stage-2 (boosting) correction.

    ``NestedWorkflowFit.fit_residuals()`` fits a real stage-2 model on each
    group's residuals but -- per its own docstring -- does not combine
    predictions across stages; combining is left to the caller. Every
    downstream dashboard consumer (Forecast, What-If) only ever reads the
    per-group ``WorkflowFit`` persisted in ``{job}_fitted.pkl`` and calls
    ``.predict()`` / ``.forecast()`` / ``.conformal_predict()`` on it, so the
    combination has to happen at the object that gets persisted there --
    otherwise the reported RMSE improvement is real but never served.

    Overriding just ``predict()`` and ``conformal_predict()`` is sufficient:
    ``WorkflowFit.forecast()`` (inherited) calls ``self.predict(...)`` and,
    for interval forecasts, ``self.conformal_predict(...)`` internally, so
    both resolve to the overridden versions here automatically.
    """

    stage_fits: List[Any] = dataclasses.field(default_factory=list)

    def predict(self, new_data: pd.DataFrame, type: str = "numeric") -> pd.DataFrame:
        result = super().predict(new_data, type=type)
        return _apply_stage_correction(result, new_data, self.stage_fits, "predict()")

    def conformal_predict(
        self,
        new_data: pd.DataFrame,
        alpha=0.05,
        method: str = "auto",
        calibration_data=None,
        cv: int = 5,
        **kwargs,
    ) -> pd.DataFrame:
        result = super().conformal_predict(
            new_data,
            alpha=alpha,
            method=method,
            calibration_data=calibration_data,
            cv=cv,
            **kwargs,
        )
        return _apply_stage_correction(
            result, new_data, self.stage_fits, "conformal_predict()"
        )


def _with_residual_correction(base_fit: "WorkflowFit", stage_fits: List[Any]) -> "WorkflowFit":
    """Wrap ``base_fit`` so predict()/forecast()/conformal_predict() include
    ``stage_fits``' correction. Returns ``base_fit`` unchanged when there is
    no residual correction to apply (e.g. the group had no predictor columns
    left for fit_residuals() to fit a stage-2 model on)."""
    if not stage_fits:
        return base_fit
    field_values = {f.name: getattr(base_fit, f.name) for f in dataclasses.fields(base_fit)}
    return _ResidualCorrectedWorkflowFit(**field_values, stage_fits=stage_fits)


class ResidualModelSpec(BaseModel):
    model_type: str = Field("linear_reg", description="Residual-stage model type")
    engine: Optional[str] = Field(None, description="Engine override")
    params: Dict[str, Any] = Field(default_factory=dict)


class FitResidualsRequest(BaseModel):
    workflow_id: str = Field(..., description="Job id with a persisted nested fit")
    model_id: Optional[str] = Field(
        None, description="Nested workflow id (defaults to the only nested fit)"
    )
    residual_model: ResidualModelSpec = Field(default_factory=ResidualModelSpec)
    n_iterations: int = Field(1, ge=1, le=5)


class GroupResidualSummary(BaseModel):
    group: str
    n_train: Optional[int] = None
    residual_rmse: Optional[float] = None


class FitResidualsResponse(BaseModel):
    workflow_id: str
    model_id: str
    n_iterations: int
    n_groups: int
    groups: List[GroupResidualSummary]
    message: str


def _build_residual_spec(spec: ResidualModelSpec):
    from services.workflow_executor import MODEL_FACTORIES, coerce_model_params

    model_type = spec.model_type
    if model_type not in MODEL_FACTORIES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown residual model_type '{model_type}'.",
        )
    params = dict(spec.params or {})
    engine = spec.engine
    if engine:
        params.setdefault("engine", engine)
    model_type, fixed_params, extra_args = coerce_model_params(model_type, params)
    factory = MODEL_FACTORIES[model_type]
    # Prefer factory(engine=...) when engine provided
    kwargs = {}
    if "engine" in fixed_params:
        kwargs["engine"] = fixed_params.pop("engine")
    elif engine:
        kwargs["engine"] = engine
    model = factory(**fixed_params, **kwargs)
    if extra_args and hasattr(model, "set_args"):
        model = model.set_args(**extra_args)
    return model


@router.post("/fit", response_model=FitResidualsResponse)
def fit_residuals(request: FitResidualsRequest) -> FitResidualsResponse:
    """Fit a residual-stage model on each nested group's training residuals."""
    job_id = validate_safe_id(request.workflow_id, "workflow_id")
    nested_path = settings.RESULTS_DIR / f"{job_id}_nested.pkl"
    if not nested_path.exists():
        raise HTTPException(
            status_code=422,
            detail=(
                "No NestedWorkflowFit persisted for this job. Residual fitting "
                "requires a nested (per-group) run that saved `_nested.pkl`."
            ),
        )

    try:
        nested_fits = load_nested_fits(nested_path)
    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Failed to load nested fits: {e}"
        ) from e

    if not isinstance(nested_fits, dict) or not nested_fits:
        raise HTTPException(status_code=404, detail="Nested fits file is empty.")

    model_id = request.model_id
    if model_id is None:
        if len(nested_fits) == 1:
            model_id = next(iter(nested_fits))
        else:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Multiple nested workflows found; pass model_id. "
                    f"Available: {list(nested_fits.keys())}"
                ),
            )
    if model_id not in nested_fits:
        raise HTTPException(
            status_code=404,
            detail=(
                f"Nested workflow '{model_id}' not found. "
                f"Available: {list(nested_fits.keys())}"
            ),
        )

    nested_fit = nested_fits[model_id]
    if not hasattr(nested_fit, "fit_residuals"):
        raise HTTPException(
            status_code=422,
            detail="Persisted object is not a NestedWorkflowFit with fit_residuals().",
        )

    residual_spec = _build_residual_spec(request.residual_model)
    try:
        updated = nested_fit.fit_residuals(
            residual_spec, n_iterations=request.n_iterations
        )
    except Exception as e:
        logger.exception("fit_residuals failed")
        raise HTTPException(
            status_code=500, detail=f"fit_residuals failed: {e}"
        ) from e

    # Persist updated nested fit + refresh per-group keys in fitted.pkl.
    # The nested file is written in full here, not with references
    # (services/fit_store.py): fitted.pkl's per-group keys are replaced below
    # by residual-corrected fits, which are not the nested group fits.
    nested_fits[model_id] = updated
    joblib.dump(nested_fits, nested_path)

    fitted_path = settings.RESULTS_DIR / f"{job_id}_fitted.pkl"
    fitted_wfs: Dict[str, Any] = {}
    if fitted_path.exists():
        try:
            fitted_wfs = joblib.load(fitted_path)
            if not isinstance(fitted_wfs, dict):
                fitted_wfs = {}
        except Exception:
            fitted_wfs = {}
    if hasattr(updated, "group_fits"):
        residual_stage_fits = getattr(updated, "residual_stage_fits", None) or {}
        corrected_group_fits: Dict[str, Any] = {
            group_name: _with_residual_correction(
                wf_fit, residual_stage_fits.get(group_name) or []
            )
            for group_name, wf_fit in updated.group_fits.items()
        }
        for group_name, served_fit in corrected_group_fits.items():
            fitted_wfs[f"{model_id}__{group_name}"] = served_fit
        first = next(iter(corrected_group_fits.values()), None)
        if first is not None:
            fitted_wfs[model_id] = first
    joblib.dump(fitted_wfs, fitted_path)

    summaries: List[GroupResidualSummary] = []
    residual_fits = getattr(updated, "residual_fits", None) or {}
    for group_name, rfit in residual_fits.items():
        n_train = None
        rmse = None
        try:
            train = getattr(updated, "group_train_data", {}).get(group_name)
            if train is not None:
                n_train = int(len(train))
        except Exception:
            pass
        try:
            if hasattr(rfit, "extract_outputs"):
                _out, _coef, stats = rfit.extract_outputs()
                if stats is not None and len(stats) > 0:
                    # Prefer train rmse / rmse rows
                    for metric_name in ("rmse", "train_rmse", "RMSE"):
                        hit = stats[stats.get("metric") == metric_name] if "metric" in stats.columns else None
                        if hit is not None and len(hit) > 0 and "value" in hit.columns:
                            rmse = float(hit["value"].iloc[0])
                            break
        except Exception:
            pass
        summaries.append(
            GroupResidualSummary(group=str(group_name), n_train=n_train, residual_rmse=rmse)
        )

    return FitResidualsResponse(
        workflow_id=job_id,
        model_id=model_id,
        n_iterations=request.n_iterations,
        n_groups=len(summaries),
        groups=summaries,
        message=(
            f"Fitted residual stage ({request.residual_model.model_type}) on "
            f"{len(summaries)} groups; corrected predictions are now served for "
            "Forecast and What-If (predict()/forecast()/conformal_predict() sum "
            "the base fit and every residual stage automatically)."
        ),
    )
