"""Signals routes: register tables, run point-in-time signal and backtest jobs, serve figures."""

import asyncio
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from py_signals.exceptions import VintageIntegrityError

from api.routes.data import _get_data
from services import asof_signal_service as asof
from services import signals_service as svc
from services.signals_serializer import SIGNAL_LABEL, to_jsonable

router = APIRouter()

_lock = threading.Lock()
_datasets: Dict[str, svc.SignalsDataset] = {}
_jobs: Dict[str, Dict[str, Any]] = {}
_panels: Dict[str, Any] = {}
_asof_figures: Dict[str, Dict[str, Dict[str, Any]]] = {}

# In-process stores are capped; the oldest finished entries are evicted first.
MAX_JOBS = 100
MAX_DATASETS = 20


def _evict(store: Dict[str, Any], limit: int, keep=lambda value: False) -> None:
    """Drop oldest entries beyond ``limit`` (caller holds ``_lock``); ``keep`` protects live ones."""
    for key in list(store):
        if len(store) <= limit:
            return
        if not keep(store[key]):
            del store[key]


class DatasetRequest(BaseModel):
    fundamentals_file_id: str = Field(..., description="Long vintage table (as_of_date, date, variable, value, value_type, publication_date)")
    forwards_file_id: str = Field(..., description="observation_date, target_period, forward_value")
    settlements_file_id: str = Field(..., description="settlement_period, settlement_value")
    target: str
    drivers: List[str]
    product_type: str = Field("outright", pattern="^(outright|spread|margin)$")


class RunRequest(BaseModel):
    dataset_id: str
    forecast_dates: Optional[List[str]] = Field(None, description="Default: the last n_forecast_dates")
    n_forecast_dates: int = Field(24, ge=svc.MIN_FORECAST_DATES, le=120)
    model: str = "linear_reg"


class BacktestRequest(RunRequest):
    n_folds: int = Field(3, ge=2, le=12)


def _dataset(dataset_id: str) -> svc.SignalsDataset:
    ds = _datasets.get(dataset_id)
    if ds is None:
        raise HTTPException(status_code=404, detail="dataset not found")
    return ds


def _dates(ds: svc.SignalsDataset, request: RunRequest) -> List[str]:
    if request.forecast_dates:
        return request.forecast_dates
    available = svc.list_vintages(ds)
    return [f"{d:%Y-%m-%d}" for d in available[-request.n_forecast_dates:]]


def _error_fields(exc: Exception) -> Dict[str, Any]:
    fields: Dict[str, Any] = {"error_type": type(exc).__name__}
    if isinstance(exc, VintageIntegrityError):
        fields["violations"] = to_jsonable(exc.violations)
    return fields


def _validated(ds: svc.SignalsDataset, request: RunRequest, n_folds: Optional[int] = None) -> List[str]:
    dates = _dates(ds, request)
    try:
        svc.validate_run(ds, dates, request.model, n_folds)
    except VintageIntegrityError as exc:
        raise HTTPException(status_code=422, detail={
            "error_type": "VintageIntegrityError", "message": str(exc),
            "violations": to_jsonable(exc.violations)})
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return dates


async def _launch(fn, *args) -> str:
    job_id = str(uuid.uuid4())
    with _lock:
        _jobs[job_id] = {"status": "running", "label": SIGNAL_LABEL}
        _evict(_jobs, MAX_JOBS, keep=lambda job: job["status"] == "running")
        for stale in [k for k in _panels if k not in _jobs]:
            del _panels[stale]

    async def runner() -> None:
        try:
            panel, result = await asyncio.to_thread(fn, *args)
            with _lock:
                if panel is not None:
                    _panels[job_id] = panel
                _jobs[job_id] = {"status": "completed", "label": SIGNAL_LABEL, "result": to_jsonable(result)}
        except Exception as exc:  # recorded for the status endpoint
            with _lock:
                _jobs[job_id] = {"status": "failed", "label": SIGNAL_LABEL, "error": str(exc),
                                 **_error_fields(exc)}

    task = asyncio.create_task(runner())
    _background.add(task)
    task.add_done_callback(_background.discard)
    return job_id


_background: set = set()


# Sample input tables for the Signals page. They are SYNTHETIC: the output of
# the pinned distillates generator (``tests/signals_fixture.py``, seed 42),
# cut to one target and its three drivers. Bundled so a first-time analyst has
# three tables of the right shape to copy; never presented as market data.
SAMPLE_DIR = Path(__file__).resolve().parents[2] / "sample_data" / "signals"
SAMPLE_TABLES: Dict[str, Dict[str, Any]] = {
    "fundamentals": {
        "filename": "signals_sample_fundamentals.csv",
        "columns": ["as_of_date", "date", "variable", "value", "value_type", "publication_date"],
    },
    "forwards": {
        "filename": "signals_sample_forwards.csv",
        "columns": ["observation_date", "target_period", "forward_value"],
    },
    "settlements": {
        "filename": "signals_sample_settlements.csv",
        "columns": ["settlement_period", "settlement_value"],
    },
}
SAMPLE_SETTINGS: Dict[str, Any] = {
    "target": "gasoil_spread_m2_m3",
    "drivers": [
        "ara_gasoil_stocks_kt",
        "oecd_eur_gasoil_diesel_stocks_mb",
        "float_storage_eur_diesel_gasoil_mb",
    ],
    "product_type": "spread",
}


@router.get("/samples")
async def sample_tables() -> Dict[str, Any]:
    """The bundled sample tables and the settings they are meant to be run with."""
    return {
        "synthetic": True,
        "description": "Synthetic sample tables (generated, not market data).",
        **SAMPLE_SETTINGS,
        "tables": [
            {"key": key, "filename": meta["filename"], "columns": meta["columns"]}
            for key, meta in SAMPLE_TABLES.items()
            if (SAMPLE_DIR / f"{key}.csv").is_file()
        ],
    }


@router.get("/samples/{table}")
async def sample_table(table: Literal["fundamentals", "forwards", "settlements"]) -> FileResponse:
    """One sample table as a CSV download. ``table`` is one of three fixed names."""
    path = SAMPLE_DIR / f"{table}.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="This sample table is not available.")
    return FileResponse(path, media_type="text/csv", filename=SAMPLE_TABLES[table]["filename"])


@router.post("/datasets")
async def register_dataset(request: DatasetRequest) -> Dict[str, Any]:
    try:
        ds = svc.build_dataset(
            _get_data(request.fundamentals_file_id),
            _get_data(request.forwards_file_id),
            _get_data(request.settlements_file_id),
            request.target,
            request.drivers,
            request.product_type,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    dates = svc.list_vintages(ds)
    if not dates:
        raise HTTPException(status_code=400, detail=(
            "no forecast dates have both driver forecasts (value_type=fundamental_forecast) "
            "and a forward curve"))
    dataset_id = str(uuid.uuid4())
    with _lock:
        _datasets[dataset_id] = ds
        _evict(_datasets, MAX_DATASETS)
    return {
        "dataset_id": dataset_id,
        "label": SIGNAL_LABEL,
        "forecast_dates": [f"{d:%Y-%m-%d}" for d in dates],
        "models": list(svc.FAIR_VALUE_MODELS),
        "figure_kinds": list(svc.FIGURE_KINDS),
    }


@router.post("/run")
async def run_signals(request: RunRequest) -> Dict[str, str]:
    ds = _dataset(request.dataset_id)
    job_id = await _launch(svc.run_signals, ds, _validated(ds, request), request.model)
    return {"job_id": job_id, "status": "pending"}


@router.post("/backtest/run")
async def run_backtest(request: BacktestRequest) -> Dict[str, str]:
    ds = _dataset(request.dataset_id)
    dates = _validated(ds, request, request.n_folds)
    job_id = await _launch(svc.run_backtest, ds, dates, request.model, request.n_folds)
    return {"job_id": job_id, "status": "pending"}


@router.get("/status/{job_id}")
async def status(job_id: str) -> Dict[str, Any]:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    return job


class TradeParams(BaseModel):
    entry_threshold: Optional[float] = Field(None, gt=0)
    cost_per_trade: Optional[float] = Field(None, ge=0)
    exit_fraction: Optional[float] = Field(None, gt=0, le=1)
    stop_multiple: Optional[float] = Field(None, gt=0)
    slippage_frac: Optional[float] = Field(None, ge=0, le=1)


class AsofRunRequest(BaseModel):
    data_source: str = Field("generated", pattern="^(generated|upload)$")
    planted_strength: float = Field(1.0, ge=0, le=50)
    seed: int = Field(42, ge=0, le=1_000_000)
    n_samples: int = Field(1800, ge=900, le=3000, description="Daily rows per group (~30 per month)")
    n_groups: int = Field(2, ge=2, le=4)
    noise_scale: float = Field(0.35, gt=0, le=5)
    min_train_months: int = Field(18, ge=12, le=36)
    variants: List[str] = Field(["planted", "null"])
    trade_params: TradeParams = TradeParams()
    fundamentals_file_id: Optional[str] = None
    curve_file_id: Optional[str] = None


@router.get("/asof/options")
async def asof_options() -> Dict[str, Any]:
    """Static workflow description for the UI; generator availability is checked live."""
    return {
        "label": SIGNAL_LABEL,
        "generator_available": asof.resolve_generator_path() is not None,
        "candidates": [{"id": k, **v} for k, v in asof.CANDIDATES.items()],
        "figure_kinds": list(asof.FIGURE_KINDS),
        "variants": list(asof.VARIANTS),
        "assumptions": asof.ASSUMPTIONS,
        "trade_param_keys": list(asof.TRADE_PARAM_KEYS),
    }


@router.post("/asof/run")
async def run_asof(request: AsofRunRequest) -> Dict[str, str]:
    bad = [v for v in request.variants if v not in asof.VARIANTS]
    if bad or not request.variants:
        raise HTTPException(status_code=400, detail=f"variants must be a non-empty subset of {list(asof.VARIANTS)}")
    fundamentals = curve = None
    if request.data_source == "upload":
        if not (request.fundamentals_file_id and request.curve_file_id):
            raise HTTPException(status_code=400, detail="upload mode needs fundamentals_file_id and curve_file_id")
        fundamentals = _get_data(request.fundamentals_file_id)
        curve = _get_data(request.curve_file_id)
    elif asof.resolve_generator_path() is None:
        raise HTTPException(status_code=503, detail=asof.GENERATOR_MISSING)
    cfg = asof.AsofConfig(
        data_source=request.data_source, planted_strength=request.planted_strength, seed=request.seed,
        n_samples=request.n_samples, n_groups=request.n_groups, noise_scale=request.noise_scale,
        min_train_months=request.min_train_months, variants=tuple(request.variants),
        trade_overrides=request.trade_params.model_dump(exclude_none=True))
    job_id = str(uuid.uuid4())
    with _lock:
        _jobs[job_id] = {"status": "running", "stage": "queued"}

    def progress(stage: str) -> None:
        with _lock:
            _jobs[job_id] = {"status": "running", "stage": stage}

    async def runner() -> None:
        try:
            result, figs = await asyncio.to_thread(asof.run_job, cfg, fundamentals, curve, progress)
            with _lock:
                _asof_figures[job_id] = figs
                _jobs[job_id] = {"status": "completed", "result": to_jsonable(result)}
        except Exception as exc:
            with _lock:
                _jobs[job_id] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}

    task = asyncio.create_task(runner())
    _background.add(task)
    task.add_done_callback(_background.discard)
    return {"job_id": job_id, "status": "pending"}


@router.get("/figure/{job_id}/{kind}")
async def figure(job_id: str, kind: str, variant: Optional[str] = None) -> Dict[str, Any]:
    if kind in asof.FIGURE_KINDS:
        figs = _asof_figures.get(job_id)
        if figs is None:
            raise HTTPException(status_code=404, detail="no as-of figures for this job")
        chosen = variant or next(iter(figs))
        if chosen not in figs:
            raise HTTPException(status_code=404, detail=f"variant must be one of {list(figs)}")
        return {"kind": kind, "variant": chosen, "figure": figs[chosen][kind]}
    if kind not in svc.FIGURE_KINDS:
        raise HTTPException(status_code=400, detail=f"kind must be one of {list(svc.FIGURE_KINDS)}")
    panel = _panels.get(job_id)
    if panel is None:
        raise HTTPException(status_code=404, detail="no divergence panel for this job")
    try:
        fig = await asyncio.to_thread(svc.make_figure, panel, kind)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"{kind} could not be drawn: {exc}")
    import json

    return {"kind": kind, "label": SIGNAL_LABEL, "figure": json.loads(fig.to_json())}
