"""
Data routes for file upload, preview, and analysis.
"""

from fastapi import APIRouter, UploadFile, File, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
import json
import uuid
import logging
from datetime import datetime
import pandas as pd
import numpy as np
import aiofiles
from pathlib import Path

from config import settings
from api.validation import validate_path_within_directory, validate_safe_id
from services.dataset_filter import derive_dataframe
from services.date_window import apply_date_window
from services.as_of import apply_as_of
from services.csv_dates import is_date_like_name, parse_date_like_columns
from py_story import variable_report
from api.schemas.data import (
    DataUploadResponse,
    DataPreviewResponse,
    ColumnInfo,
    ColumnAnalysisResponse,
    ColumnRolesRequest,
)

logger = logging.getLogger(__name__)

router = APIRouter()

# In-memory cache for uploaded data (for demo purposes)
# In production, use Redis or database.
#
# M7: bound the cache so a long-lived dev server doesn't grow without limit.
# Backed by an OrderedDict used as an LRU; the oldest entry is evicted once the
# size cap is exceeded. A lock keeps it safe enough for the threaded dev server.
from collections import OrderedDict as _OrderedDict
import threading as _threading

_MAX_CACHED_DATASETS = 50
_data_cache: "_OrderedDict[str, pd.DataFrame]" = _OrderedDict()
_data_cache_lock = _threading.Lock()


def _cache_set(file_id: str, df: pd.DataFrame) -> None:
    """Insert/refresh a dataset in the bounded LRU cache, evicting the oldest
    entries once the size cap is exceeded."""
    with _data_cache_lock:
        if file_id in _data_cache:
            _data_cache.move_to_end(file_id)
        _data_cache[file_id] = df
        while len(_data_cache) > _MAX_CACHED_DATASETS:
            _data_cache.popitem(last=False)


# ============================================================================
# Dataset Metadata (JSON Sidecar Pattern)
# ============================================================================


class SavedDataset(BaseModel):
    """Metadata for a saved/bookmarked dataset."""
    file_id: str
    name: str
    original_filename: str
    saved_at: str
    rows: int
    columns: int
    column_names: List[str]
    file_size_bytes: int
    column_roles: Optional[List[dict]] = None


def _metadata_path(file_id: str) -> Path:
    """Return the path to the JSON sidecar metadata file for a dataset."""
    return settings.UPLOAD_DIR / f"{file_id}.meta.json"


def _read_metadata(file_id: str) -> Optional[dict]:
    """Read metadata sidecar for a given file_id. Returns None if not found."""
    path = _metadata_path(file_id)
    if path.exists():
        return json.loads(path.read_text())
    return None


def _write_metadata(meta: dict) -> None:
    """Write metadata sidecar for a given dataset."""
    path = _metadata_path(meta["file_id"])
    path.write_text(json.dumps(meta, indent=2))


def _find_data_file(file_id: str) -> Optional[Path]:
    """Find the data file on disk for a given file_id (any supported extension)."""
    for ext in [".csv", ".parquet", ".pq"]:
        file_path = settings.UPLOAD_DIR / f"{file_id}{ext}"
        if file_path.exists():
            return file_path
    return None


def _create_metadata_for_file(file_id: str, filename: str, df: pd.DataFrame) -> dict:
    """Create a metadata dict from a file_id, filename, and loaded DataFrame."""
    data_file = _find_data_file(file_id)
    file_size = data_file.stat().st_size if data_file else 0
    meta = {
        "file_id": file_id,
        "name": filename,
        "original_filename": filename,
        "saved_at": datetime.utcnow().isoformat() + "Z",
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "file_size_bytes": file_size,
    }
    return meta


@router.delete("/uploads")
async def bulk_delete_uploads(
    prefix: str = Query("", description="Original filename prefix to match."),
) -> dict:
    """Delete every upload whose original filename starts with the given prefix.

    Empty prefix is rejected to prevent accidental full wipe. Returns the list
    of deleted file_ids plus a count.
    """
    if not prefix.strip():
        raise HTTPException(
            status_code=400,
            detail="prefix query parameter is required (empty prefix would delete everything).",
        )
    deleted: list[str] = []
    for meta_path in settings.UPLOAD_DIR.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, json.JSONDecodeError) as e:
            logger.warning(f"Skipping unreadable metadata {meta_path}: {e}")
            continue
        filename = meta.get("original_filename") or meta.get("name") or ""
        if not filename.startswith(prefix):
            continue
        fid = meta.get("file_id")
        data_file = _find_data_file(fid) if fid else None
        if data_file:
            data_file.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        if fid:
            _data_cache.pop(fid, None)
            deleted.append(fid)
    return {"deleted": deleted, "count": len(deleted)}


@router.post("/upload", response_model=DataUploadResponse)
async def upload_file(
    request: Request,
    file: UploadFile = File(...),
    save: bool = Query(
        True,
        description=(
            "Also list the file in the saved datasets (GET /datasets). False keeps "
            "it usable by its file_id without listing it; POST /datasets/save "
            "can save it later."
        ),
    ),
) -> DataUploadResponse:
    """
    Upload a CSV or Parquet file.

    Returns file_id, preview data, and column information. With ``save=false``
    no metadata sidecar is written, so the upload is not a saved dataset.
    """
    # M-S4: reject oversize payloads before reading the body. Using the
    # Content-Length header lets us bail out early; we still double-check
    # the actual bytes below so a spoofed header can't sneak past the cap.
    max_bytes = settings.MAX_UPLOAD_SIZE
    max_mb = max_bytes // (1024 * 1024)
    oversize_hint = (
        f"File exceeds {max_mb} MB limit. Split the file into smaller "
        "chunks (streaming upload is not yet supported) or raise the cap "
        "via MAX_UPLOAD_SIZE in the dashboard config."
    )
    try:
        content_length = int(request.headers.get("content-length", "0") or "0")
    except (TypeError, ValueError):
        content_length = 0
    if content_length > max_bytes:
        raise HTTPException(status_code=413, detail=oversize_hint)

    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    file_ext = Path(file.filename).suffix.lower()
    if file_ext not in [".csv", ".parquet", ".pq"]:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Use CSV or Parquet.",
        )

    # Generate file ID
    file_id = str(uuid.uuid4())

    # Save file
    file_path = settings.UPLOAD_DIR / f"{file_id}{file_ext}"
    async with aiofiles.open(file_path, "wb") as f:
        content = await file.read()
        if len(content) > max_bytes:
            # Clean up partial/empty placeholder before surfacing the cap
            file_path.unlink(missing_ok=True)
            raise HTTPException(status_code=413, detail=oversize_hint)
        await f.write(content)

    # Load data
    try:
        if file_ext == ".csv":
            df = parse_date_like_columns(pd.read_csv(file_path, parse_dates=True))
        else:
            df = pd.read_parquet(file_path)
    except Exception as e:
        # Clean up file on error
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Error reading file: {str(e)}")

    # Cache data
    _cache_set(file_id, df)

    # Auto-create metadata sidecar for persistence across sessions
    if save:
        try:
            meta = _create_metadata_for_file(file_id, file.filename, df)
            _write_metadata(meta)
        except Exception as e:
            logger.warning(f"Failed to write metadata sidecar for {file_id}: {e}")

    # Analyze columns
    columns = _analyze_columns(df)

    # Get preview (first 100 rows)
    preview = df.head(100).to_dict(orient="records")

    return DataUploadResponse(
        file_id=file_id,
        filename=file.filename,
        rows=len(df),
        columns=columns,
        preview=preview,
        saved=save,
    )


@router.get("/list")
async def list_files() -> List[dict]:
    """List all uploaded files."""
    files = []
    for file_id, df in _data_cache.items():
        files.append({
            "file_id": file_id,
            "rows": len(df),
            "columns": len(df.columns),
        })
    return files


# ============================================================================
# Persistent Dataset Management
# ============================================================================


class ColumnRoleRecord(BaseModel):
    """One column role stored with a saved dataset."""
    column: str
    role: str


class SaveDatasetRequest(BaseModel):
    """Request to save/bookmark a dataset."""
    file_id: str
    name: Optional[str] = None
    column_roles: Optional[List[ColumnRoleRecord]] = None
    save_as: bool = False


class DeriveDatasetRequest(BaseModel):
    """Request to materialise a filtered copy of an uploaded dataset."""
    file_id: str
    drop_columns: List[str] = []
    group_column: Optional[str] = None
    drop_groups: List[str] = []


def _role_dicts(roles: Optional[List[ColumnRoleRecord]]) -> Optional[List[dict]]:
    if roles is None:
        return None
    return [{"column": role.column, "role": role.role} for role in roles]


def _saved_name_taken(name: str) -> bool:
    target = name.strip()
    for meta_path in settings.UPLOAD_DIR.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
        except Exception:
            continue
        if str(meta.get("name", "")).strip() == target:
            return True
    return False


def _json_records(df: pd.DataFrame, limit: int = 100) -> List[dict]:
    """Preview records that FastAPI can encode (datetimes as strings, nulls as None)."""
    view = df.head(limit).copy()
    for col in view.columns:
        if pd.api.types.is_datetime64_any_dtype(view[col]):
            view[col] = view[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    view = view.astype(object).where(pd.notna(view), None)
    return view.to_dict(orient="records")


def _write_dataset_csv(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    for col in out.columns:
        if pd.api.types.is_datetime64_any_dtype(out[col]):
            out[col] = out[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out.to_csv(path, index=False)


def _materialise_cached_dataset(file_id: str) -> Optional[Path]:
    """Write a frame held only in the cache to ``UPLOAD_DIR/{file_id}.csv``.

    Returns the written path, or None when the id is not cached.
    """
    with _data_cache_lock:
        df = _data_cache.get(file_id)
    if df is None:
        return None
    dest = settings.UPLOAD_DIR / f"{file_id}.csv"
    _write_dataset_csv(df, dest)
    return dest


@router.get("/datasets", response_model=List[SavedDataset])
async def list_saved_datasets() -> List[SavedDataset]:
    """List all saved datasets by scanning UPLOAD_DIR for .meta.json sidecar files."""
    datasets = []
    for meta_path in settings.UPLOAD_DIR.glob("*.meta.json"):
        try:
            meta = json.loads(meta_path.read_text())
            # Verify the data file still exists
            file_id = meta["file_id"]
            if _find_data_file(file_id) is not None:
                datasets.append(SavedDataset(**meta))
        except Exception as e:
            logger.warning(f"Skipping invalid metadata file {meta_path}: {e}")

    # Sort by saved_at descending (most recent first)
    datasets.sort(key=lambda d: d.saved_at, reverse=True)
    return datasets


@router.post("/datasets/save", response_model=SavedDataset)
async def save_dataset(request: SaveDatasetRequest) -> SavedDataset:
    """Save/bookmark a dataset by creating a metadata sidecar file.

    If the dataset already has a sidecar, this updates the name and saved_at timestamp.
    A dataset that lives only in the in-memory cache (a bundled sample loaded
    through ``/sample-datasets/{name}/load``) is written to ``UPLOAD_DIR`` first,
    so it is listed by ``GET /datasets`` and reloads after a restart.
    """
    validate_safe_id(request.file_id, "file_id")
    data_file = _find_data_file(request.file_id)
    if data_file is None:
        data_file = _materialise_cached_dataset(request.file_id)
    if data_file is None:
        raise HTTPException(status_code=404, detail=f"Data file not found for id: {request.file_id}")

    if request.save_as:
        chosen = (request.name or "").strip()
        if not chosen:
            raise HTTPException(status_code=400, detail="Enter a name")
        if _saved_name_taken(chosen):
            raise HTTPException(
                status_code=409,
                detail="A saved dataset already uses that name",
            )
        return _save_dataset_copy(request.file_id, chosen, request.column_roles)

    # Load data to extract metadata
    df = _get_data(request.file_id)

    # Determine name: use provided name, existing metadata name, or original filename
    existing_meta = _read_metadata(request.file_id)
    if request.name:
        display_name = request.name
    elif existing_meta and existing_meta.get("name"):
        display_name = existing_meta["name"]
    else:
        display_name = data_file.name

    # Preserve original_filename from existing metadata if available
    original_filename = data_file.name
    if existing_meta and existing_meta.get("original_filename"):
        original_filename = existing_meta["original_filename"]

    meta = {
        "file_id": request.file_id,
        "name": display_name,
        "original_filename": original_filename,
        "saved_at": datetime.utcnow().isoformat() + "Z",
        "rows": len(df),
        "columns": len(df.columns),
        "column_names": list(df.columns),
        "file_size_bytes": data_file.stat().st_size,
    }
    roles = _role_dicts(request.column_roles)
    if roles is not None:
        meta["column_roles"] = roles
    elif existing_meta and existing_meta.get("column_roles"):
        meta["column_roles"] = existing_meta["column_roles"]

    _write_metadata(meta)
    return SavedDataset(**meta)


def _save_dataset_copy(
    file_id: str,
    name: str,
    column_roles: Optional[List[ColumnRoleRecord]],
) -> SavedDataset:
    """Write a new file id that bookmarks ``file_id`` under ``name``."""
    df = _get_data(file_id)
    new_id = str(uuid.uuid4())
    dest = settings.UPLOAD_DIR / f"{new_id}.csv"
    _write_dataset_csv(df, dest)
    _cache_set(new_id, df.copy())
    meta = _create_metadata_for_file(new_id, name, df)
    meta["name"] = name
    meta["original_filename"] = name if name.endswith(".csv") else "{0}.csv".format(name)
    roles = _role_dicts(column_roles)
    if roles is not None:
        meta["column_roles"] = roles
    _write_metadata(meta)
    return SavedDataset(**meta)


@router.post("/datasets/derive", response_model=DataUploadResponse)
async def derive_dataset(request: DeriveDatasetRequest) -> DataUploadResponse:
    """Filter rows and columns into a new dataset file.

    The parent file is left unchanged. Metadata (and therefore the saved
    sidebar) is written later by Save as, so a filtered working copy does
    not appear until the user names it.
    """
    validate_safe_id(request.file_id, "file_id")
    df = _get_data(request.file_id)
    try:
        derived = derive_dataframe(
            df,
            drop_columns=request.drop_columns,
            group_column=request.group_column,
            drop_groups=request.drop_groups,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    new_id = str(uuid.uuid4())
    dest = settings.UPLOAD_DIR / "{0}.csv".format(new_id)
    _write_dataset_csv(derived, dest)
    _cache_set(new_id, derived)
    parent = _read_metadata(request.file_id)
    parent_name = parent.get("name") if parent else None
    filename = "{0} (filtered)".format(parent_name) if parent_name else "filtered.csv"
    return DataUploadResponse(
        file_id=new_id,
        filename=filename,
        rows=len(derived),
        columns=_analyze_columns(derived),
        preview=_json_records(derived),
    )


@router.delete("/datasets/{file_id}")
async def delete_saved_dataset(
    file_id: str,
    delete_data: bool = Query(False, description="Also delete the underlying data file"),
) -> dict:
    """Delete a saved dataset's metadata sidecar. Optionally delete the data file too.

    With ``delete_data=true`` the id may also name a data file that has no
    sidecar (an upload sent with ``save=false``, a derived copy, a dataset whose
    listing was already deleted): that file is removed. Without it, an id with
    no sidecar is a 404, as there is nothing to remove from the listing.
    """
    validate_safe_id(file_id, "file_id")
    meta_path = _metadata_path(file_id)
    has_sidecar = meta_path.exists()
    data_file = _find_data_file(file_id) if delete_data else None
    if data_file is not None:
        validate_path_within_directory(data_file, settings.UPLOAD_DIR)
    if not has_sidecar and data_file is None:
        raise HTTPException(status_code=404, detail=f"No saved dataset found for id: {file_id}")

    if has_sidecar:
        meta_path.unlink()

    if delete_data:
        if data_file is not None:
            data_file.unlink(missing_ok=True)
        # Also remove from cache
        _data_cache.pop(file_id, None)

    return {"status": "ok", "file_id": file_id, "data_deleted": delete_data}


@router.post("/datasets/{file_id}/load", response_model=DataUploadResponse)
async def load_saved_dataset(file_id: str) -> DataUploadResponse:
    """Load a saved dataset into the data cache and return preview response.

    Same response format as the upload endpoint so the frontend can treat it
    identically to a fresh upload.
    """
    validate_safe_id(file_id, "file_id")
    # Read metadata to get the original filename
    meta = _read_metadata(file_id)
    if meta is None:
        raise HTTPException(status_code=404, detail=f"No saved dataset found for id: {file_id}")

    # Verify data file exists
    data_file = _find_data_file(file_id)
    if data_file is None:
        raise HTTPException(status_code=404, detail=f"Data file not found for id: {file_id}")

    # Load data into cache via _get_data
    df = _get_data(file_id)

    # Analyze columns and build preview
    columns = _analyze_columns(df)
    preview = df.head(100).to_dict(orient="records")

    return DataUploadResponse(
        file_id=file_id,
        filename=meta.get("original_filename", meta.get("name", data_file.name)),
        rows=len(df),
        columns=columns,
        preview=preview,
        column_roles=meta.get("column_roles"),
    )


@router.get("/{file_id}/columns")
async def get_columns(file_id: str) -> List[ColumnInfo]:
    """Get column information for a file."""
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)
    return _analyze_columns(df)


@router.get("/preview/{file_id}", response_model=DataPreviewResponse)
async def get_preview(
    file_id: str,
    rows: int = 100,
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    start: Optional[str] = None,
    end: Optional[str] = None,
    trim_to_common_start: bool = False,
    vintage_column: Optional[str] = None,
    as_of_date: Optional[str] = None,
    as_of_selection: str = "latest",
) -> DataPreviewResponse:
    """Get data preview with statistics.

    Optional as-of and date-window query params filter rows before the
    preview is built. With none of them set, the response matches the
    unfiltered file. As-of runs first, then the date window.
    """
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)
    date_window = None
    as_of_meta = None
    if vintage_column or as_of_date:
        try:
            df, as_of_meta = apply_as_of(
                df,
                {
                    "vintage_column": vintage_column,
                    "as_of_date": as_of_date,
                    "selection": as_of_selection,
                },
                date_column=date_column,
                group_column=group_column,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    window_requested = bool(start or end or trim_to_common_start)
    if window_requested:
        try:
            df, date_window = apply_date_window(
                df,
                date_column=date_column,
                group_column=group_column,
                start=start,
                end=end,
                trim_to_common_start=trim_to_common_start,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    preview = df.head(rows).to_dict(orient="records")
    columns = _analyze_columns(df)

    # Compute min/max date ranges over the FULL dataset for datetime columns
    date_ranges = {}
    datetime_cols = [col for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col])]
    for col in datetime_cols:
        non_null = df[col].dropna()
        if len(non_null) > 0:
            date_ranges[col] = {
                "minDate": str(non_null.min().date()),
                "maxDate": str(non_null.max().date()),
            }

    # Compute per-group stats over the FULL dataset for object/category columns
    group_stats = {}
    # Text columns: object (pandas 2) or StringDtype (pandas 3 reads text as str).
    group_cols = [
        col
        for col in df.columns
        if pd.api.types.is_object_dtype(df[col])
        or pd.api.types.is_string_dtype(df[col])
        or isinstance(df[col].dtype, pd.CategoricalDtype)
    ]
    for gcol in group_cols:
        # Only compute for columns that look like groups (reasonable number of unique values)
        nunique = df[gcol].nunique()
        if 2 <= nunique <= 200:
            stats_list = []
            for gval, gdf in df.groupby(gcol, observed=True):
                entry = {"group": str(gval), "count": len(gdf)}
                # Add date ranges per group if a datetime column exists
                if datetime_cols:
                    dcol = datetime_cols[0]  # Use first datetime column
                    non_null_dates = gdf[dcol].dropna()
                    if len(non_null_dates) > 0:
                        entry["minDate"] = str(non_null_dates.min().date())
                        entry["maxDate"] = str(non_null_dates.max().date())
                stats_list.append(entry)
            stats_list.sort(key=lambda x: x["group"])
            group_stats[gcol] = stats_list

    return DataPreviewResponse(
        file_id=file_id,
        rows=len(df),
        columns=columns,
        preview=preview,
        date_ranges=date_ranges if date_ranges else None,
        group_stats=group_stats if group_stats else None,
        date_window=date_window,
        as_of=as_of_meta,
    )


_PDF_INSTALL_HINT = (
    'PDF needs the report extra (pip install -e ".[report]") and the Pango system libraries.'
)


def _pdf_capability():
    """Return whether WeasyPrint can be imported. Rendering still needs Pango."""
    try:
        import weasyprint  # noqa: F401
    except Exception:
        return False, _PDF_INSTALL_HINT
    return True, ""


@router.get("/variable-report-capabilities")
def variable_report_capabilities() -> Dict[str, Any]:
    """Tell the Data Explorer whether the PDF download can be offered."""
    available, detail = _pdf_capability()
    return {"pdf": available, "detail": detail}


@router.get("/variable-report/{file_id}")
def get_variable_report(
    file_id: str,
    var: str = Query(..., description="Column to describe"),
    target: Optional[str] = Query(None, description="Outcome column"),
    date_col: Optional[str] = Query(None, description="Datetime column used to order the series"),
    group_col: Optional[str] = Query(None, description="Panel id column"),
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    vintage_column: Optional[str] = None,
    as_of_date: Optional[str] = None,
    as_of_selection: str = "latest",
    format: str = "html",
):
    """Download a one-page HTML EDA pack for one column of an uploaded file.

    When an as-of snapshot is supplied, the pack is built from that vintage
    only, matching preview and explore.
    """
    validate_safe_id(file_id, "file_id")
    frame = _get_data(file_id)
    if vintage_column or as_of_date:
        try:
            frame, _as_of_meta = apply_as_of(
                frame,
                {
                    "vintage_column": vintage_column,
                    "as_of_date": as_of_date,
                    "selection": as_of_selection,
                },
                date_column=date_column or date_col,
                group_column=group_column or group_col,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    if format not in ("html", "pdf"):
        raise HTTPException(status_code=400, detail="format must be 'html' or 'pdf'")
    try:
        document = variable_report(
            frame,
            var,
            target=target or None,
            date_col=date_col or None,
            group_col=group_col or None,
            output=format,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImportError as exc:
        raise HTTPException(status_code=501, detail=str(exc) or _PDF_INSTALL_HINT) from exc
    safe_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in var) or "variable"
    if format == "pdf":
        return Response(
            content=document,
            media_type="application/pdf",
            headers={
                "Content-Disposition": 'attachment; filename="%s-variable-report.pdf"' % safe_name
            },
        )
    return HTMLResponse(
        content=document,
        headers={
            "Content-Disposition": 'attachment; filename="%s-variable-report.html"' % safe_name
        },
    )


def _explore_records(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Rows of ``df`` as JSON records for the exploration charts.

    Datetime cells become ``YYYY-MM-DDTHH:MM:SS`` text and a missing cell
    becomes ``None``. Works on a shallow copy, so ``df`` (which may be the
    cached upload) is never written to.
    """
    out = df.copy(deep=False)
    for col in out.select_dtypes(include=["datetime", "datetimetz"]).columns:
        out[col] = out[col].dt.strftime("%Y-%m-%dT%H:%M:%S")
    out = out.astype(object)
    return out.where(out.notna(), None).to_dict(orient="records")


def _filter_groups(df: pd.DataFrame, group_col: Optional[str], groups: Optional[str]) -> pd.DataFrame:
    """Keep the rows whose ``group_col`` value is in the comma-separated ``groups``."""
    if not (group_col and groups):
        return df
    if group_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Group column not found: {group_col}")
    group_list = [g.strip() for g in groups.split(",")]
    return df[df[group_col].astype(str).isin(group_list)]


@router.get("/explore/{file_id}")
async def get_explore_data(
    file_id: str,
    group_col: Optional[str] = None,
    groups: Optional[str] = None,
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    vintage_column: Optional[str] = None,
    as_of_date: Optional[str] = None,
    as_of_selection: str = "latest",
) -> Dict[str, Any]:
    """Return every row of the file (or of the chosen groups) for exploration charts.

    Unlike /preview, which returns the first N rows, this endpoint returns all
    rows matching the filter, so the charts and the row count describe the
    whole file. There is no row cap.

    Parameters:
        group_col: Column name to filter on
        groups: Comma-separated group values to include
        vintage_column / as_of_date / as_of_selection: optional as-of snapshot,
            applied before the group filter (needs date_column)
    """
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)
    as_of_meta = None
    if vintage_column or as_of_date:
        try:
            df, as_of_meta = apply_as_of(
                df,
                {
                    "vintage_column": vintage_column,
                    "as_of_date": as_of_date,
                    "selection": as_of_selection,
                },
                date_column=date_column,
                group_column=group_column,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    df = _filter_groups(df, group_col, groups)

    payload = {
        "rows": len(df),
        "data": _explore_records(df),
    }
    if as_of_meta is not None:
        payload["as_of"] = as_of_meta
    return payload


def _spaced_as_of_days(days: List[pd.Timestamp], count: int) -> List[pd.Timestamp]:
    """The last day of each of ``count`` equal slices of the sorted ``days``.

    The latest day is always included. Fewer days than ``count`` returns all
    of them.
    """
    total = len(days)
    if total <= count:
        return list(days)
    picked = sorted({-(-(i + 1) * total // count) - 1 for i in range(count)})
    return [days[i] for i in picked]


@router.get("/explore/{file_id}/as-of-panels")
async def get_explore_as_of_panels(
    file_id: str,
    vintage_column: str,
    date_column: str,
    group_column: Optional[str] = None,
    as_of_selection: str = "latest",
    as_of_date: Optional[str] = None,
    panels: int = Query(6, ge=2, le=12),
    group_col: Optional[str] = None,
    groups: Optional[str] = None,
    columns: List[str] = Query(..., min_length=1),
) -> Dict[str, Any]:
    """Point-in-time snapshots of the file on evenly spaced as-of dates.

    Takes the distinct days of ``vintage_column`` (none later than
    ``as_of_date`` when it is given), picks ``panels`` of them evenly spaced
    with the latest always included, and returns for each the rows
    ``apply_as_of`` keeps on that day: the same rows /explore returns for that
    ``as_of_date``. The exploration scatter draws one panel per snapshot.

    Parameters:
        vintage_column: Column holding each row's publication (as-of) date
        date_column: Observation-date column
        group_column: Series column for the as-of selection, when the table has one
        as_of_selection: "latest" (latest vintage known by the day) or "exact"
        as_of_date: Optional upper bound for the panel dates
        panels: Number of snapshots, 2 to 12
        group_col / groups: Same row filter as /explore
        columns: Columns each snapshot's rows carry (repeat the parameter per
            column). Required: a snapshot can hold most of the file, so the
            caller names the columns it plots instead of receiving all of them.
    """
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)
    if vintage_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Vintage column not found: {vintage_column}")
    if date_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Date column not found: {date_column}")

    unknown = [name for name in columns if name not in df.columns]
    if unknown:
        raise HTTPException(status_code=400, detail="Columns not found: {0}".format(", ".join(unknown)))
    wanted = set(columns)
    returned: List[str] = [name for name in df.columns if name in wanted]
    # The snapshots are selected on a frame holding only the returned
    # columns and the ones the selection and the group filter read.
    needed = wanted | {vintage_column, date_column, group_column, group_col}
    df = df[[name for name in df.columns if name in needed]]

    stamps = pd.to_datetime(df[vintage_column], errors="coerce").dropna()
    days = sorted(pd.Timestamp(day) for day in stamps.dt.normalize().unique())
    if as_of_date:
        try:
            cutoff = pd.Timestamp(as_of_date).normalize()
        except (ValueError, TypeError):
            raise HTTPException(status_code=400, detail=f"Invalid as_of_date: {as_of_date}")
        days = [day for day in days if day <= cutoff]

    snapshots: List[Dict[str, Any]] = []
    # Every snapshot is held in memory as row records until the response is sent,
    # so the cells they add up to are bounded (0 = no limit). A snapshot is
    # counted before its records are built, so a refused request never builds
    # more than the limit.
    max_cells = int(settings.EXPLORE_AS_OF_MAX_CELLS or 0)
    total_cells = 0
    for day in _spaced_as_of_days(days, panels):
        label = str(day.date())
        try:
            frame, _meta = apply_as_of(
                df,
                {
                    "vintage_column": vintage_column,
                    "as_of_date": label,
                    "selection": as_of_selection,
                },
                date_column=date_column,
                group_column=group_column,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        frame = _filter_groups(frame, group_col, groups)[returned]
        total_cells += len(frame) * len(returned)
        if max_cells and total_cells > max_cells:
            raise HTTPException(
                status_code=422,
                detail=(
                    "These as-of panels would return more than {0:,} cells ({1} columns over "
                    "{2} panels so far). Ask for fewer panels or fewer columns.".format(
                        max_cells, len(returned), len(snapshots) + 1
                    )
                ),
            )
        snapshots.append({"as_of_date": label, "rows": len(frame), "data": _explore_records(frame)})

    return {
        "vintage_column": vintage_column,
        "date_column": date_column,
        "selection": as_of_selection,
        "as_of_dates_total": len(days),
        "panels": snapshots,
    }


@router.post("/analyze/{file_id}", response_model=ColumnAnalysisResponse)
async def analyze_columns(
    file_id: str,
    date_column: Optional[str] = None,
    group_column: Optional[str] = None,
    vintage_column: Optional[str] = None,
    as_of_date: Optional[str] = None,
    as_of_selection: str = "latest",
) -> ColumnAnalysisResponse:
    """Analyze columns and suggest types/roles.

    Optional as-of query params profile the vintage snapshot instead of
    every revision. With none of them set, the profile matches the file.
    """
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)
    if vintage_column or as_of_date:
        try:
            df, _as_of_meta = apply_as_of(
                df,
                {
                    "vintage_column": vintage_column,
                    "as_of_date": as_of_date,
                    "selection": as_of_selection,
                },
                date_column=date_column,
                group_column=group_column,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
    columns = _analyze_columns(df)

    return ColumnAnalysisResponse(columns=columns)


class SampleDatasetDetail(BaseModel):
    """Detailed sample dataset info for frontend."""
    name: str
    display_name: str
    description: str
    rows: int
    columns: int
    difficulty: str
    use_case: str
    has_groups: bool
    default_outcome: str
    default_date: Optional[str] = None
    default_group: Optional[str] = None


@router.get("/sample-datasets", response_model=List[SampleDatasetDetail])
async def list_sample_datasets() -> List[SampleDatasetDetail]:
    """List bundled sample datasets with configuration hints for auto-setup."""
    sample_dir = Path(__file__).parent.parent.parent / "sample_data"
    datasets = []

    bundled = [
        {
            "name": "airpassengers",
            "display_name": "Air Passengers",
            "description": "Classic monthly airline passengers (1949-1960). Great for learning univariate time series forecasting.",
            "difficulty": "beginner",
            "use_case": "Simple univariate forecasting",
            "has_groups": False,
            "default_outcome": "passengers",
            "default_date": "date",
            "default_group": None,
        },
        {
            "name": "boston_housing",
            "display_name": "Housing Prices",
            "description": "Housing price prediction with 10 features. Ideal for regression model comparison.",
            "difficulty": "beginner",
            "use_case": "Cross-sectional regression",
            "has_groups": False,
            "default_outcome": "medv",
            "default_date": None,
            "default_group": None,
        },
        {
            "name": "preem",
            "display_name": "Preem Refinery Margin",
            "description": "Monthly refinery margin drivers (crack spreads) with a target margin (2020-2024). Multivariate time series regression with exogenous predictors.",
            "difficulty": "intermediate",
            "use_case": "Multivariate margin forecasting with exogenous features",
            "has_groups": False,
            "default_outcome": "target",
            "default_date": "date",
            "default_group": None,
        },
        {
            "name": "refinery_margins",
            "display_name": "Refinery Margins by Country",
            "description": "Monthly refinery throughput and crude/product crack margins across 10 countries (2006+). Panel forecasting with exogenous benchmarks.",
            "difficulty": "advanced",
            "use_case": "Panel forecasting with exogenous benchmarks",
            "has_groups": True,
            "default_outcome": "refinery_kbd",
            "default_date": "date",
            "default_group": "country",
        },
        {
            "name": "jodi_crude_production",
            "display_name": "JODI Crude Oil Production",
            "description": "Monthly crude oil production by country from JODI (2002+, 49 countries, KBD). Large multi-series panel for grouped/global forecasting.",
            "difficulty": "advanced",
            "use_case": "Grouped / global panel forecasting",
            "has_groups": True,
            "default_outcome": "value",
            "default_date": "date",
            "default_group": "country",
        },
        {
            "name": "jodi_refinery_production",
            "display_name": "JODI Refinery Intake",
            "description": "Monthly refinery intake by country from JODI (2002+, 49 countries, KBD). Large multi-series panel for grouped/global forecasting.",
            "difficulty": "advanced",
            "use_case": "Grouped / global panel forecasting",
            "has_groups": True,
            "default_outcome": "value",
            "default_date": "date",
            "default_group": "country",
        },
        {
            "name": "european_gas_demand",
            "display_name": "European Gas Demand and Weather",
            "description": "Daily gas demand with temperature and wind speed for 24 European countries (2013-2024). Large daily panel with weather drivers.",
            "difficulty": "advanced",
            "use_case": "Daily panel demand forecasting with weather predictors",
            "has_groups": True,
            "default_outcome": "gas_demand",
            "default_date": "date",
            "default_group": "country",
        },
        {
            "name": "commodity_futures",
            "display_name": "Commodity Futures Prices",
            "description": "Daily open, high, low, close and volume for 24 commodity futures in 5 categories (2000-2024). Large daily panel of price series.",
            "difficulty": "advanced",
            "use_case": "Daily panel price forecasting by commodity",
            "has_groups": True,
            "default_outcome": "close",
            "default_date": "date",
            "default_group": "commodity",
        },
    ]

    for info in bundled:
        csv_path = sample_dir / f"{info['name']}.csv"
        if csv_path.exists():
            df = pd.read_csv(csv_path, nrows=1)
            # Get actual row count without reading entire file
            with open(csv_path, 'r') as f:
                row_count = sum(1 for _ in f) - 1  # subtract header

            datasets.append(SampleDatasetDetail(
                name=info["name"],
                display_name=info["display_name"],
                description=info["description"],
                rows=row_count,
                columns=len(df.columns),
                difficulty=info["difficulty"],
                use_case=info["use_case"],
                has_groups=info["has_groups"],
                default_outcome=info["default_outcome"],
                default_date=info.get("default_date"),
                default_group=info.get("default_group"),
            ))

    return datasets


@router.post("/sample-datasets/{name}/load", response_model=DataUploadResponse)
async def load_sample_dataset(name: str) -> DataUploadResponse:
    """Load a bundled sample dataset from CSV file on disk."""
    # Validate name to prevent path traversal (e.g. name="../../etc/passwd")
    validate_safe_id(name, "name")
    sample_dir = Path(__file__).parent.parent.parent / "sample_data"
    csv_path = sample_dir / f"{name}.csv"
    # Belt-and-suspenders: ensure resolved path stays inside sample_data/
    try:
        from api.validation import validate_path_within_directory
        validate_path_within_directory(csv_path, sample_dir)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid dataset name.")

    if not csv_path.exists():
        raise HTTPException(status_code=404, detail=f"Sample dataset '{name}' not found")

    file_id = str(uuid.uuid4())

    try:
        df = parse_date_like_columns(pd.read_csv(csv_path, parse_dates=True))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading sample dataset: {str(e)}")

    _cache_set(file_id, df)
    columns = _analyze_columns(df)
    preview = df.head(100).to_dict(orient="records")

    return DataUploadResponse(
        file_id=file_id,
        filename=f"{name}.csv",
        rows=len(df),
        columns=columns,
        preview=preview,
    )


@router.post("/samples/{name}/load", response_model=DataUploadResponse)
async def load_sample(name: str) -> DataUploadResponse:
    """Load a sample dataset by its older name.

    This endpoint is deprecated. Use /sample-datasets/{name}/load instead.
    """
    # Only genuine renames belong here (same data, different file name), never
    # a substitution to an unrelated dataset. Any other name is passed through
    # unchanged, so a name with no file in sample_data answers 404.
    name_map = {
        "air_passengers": "airpassengers",
    }
    mapped_name = name_map.get(name, name)
    return await load_sample_dataset(mapped_name)


@router.post("/roles/{file_id}")
async def set_column_roles(file_id: str, roles: ColumnRolesRequest) -> dict:
    """Set column roles for a dataset."""
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)

    # Validate columns exist
    all_cols = set(df.columns)
    if roles.outcome not in all_cols:
        raise HTTPException(status_code=400, detail=f"Outcome column '{roles.outcome}' not found")
    if roles.date and roles.date not in all_cols:
        raise HTTPException(status_code=400, detail=f"Date column '{roles.date}' not found")
    if roles.group and roles.group not in all_cols:
        raise HTTPException(status_code=400, detail=f"Group column '{roles.group}' not found")

    invalid_predictors = set(roles.predictors) - all_cols
    if invalid_predictors:
        raise HTTPException(status_code=400, detail=f"Predictor columns not found: {invalid_predictors}")

    return {"status": "ok", "roles": roles.model_dump()}


def _get_data(file_id: str) -> pd.DataFrame:
    """Get data from cache or disk."""
    # Central path-traversal guard: every caller resolves file_id into an
    # UPLOAD_DIR path below, so validating here protects the POST endpoints
    # (decompose / quality / statistical-tests) that don't validate at the
    # handler level, plus external callers like story.create_story.
    validate_safe_id(file_id, "file_id")
    if file_id in _data_cache:
        with _data_cache_lock:
            if file_id in _data_cache:
                _data_cache.move_to_end(file_id)  # LRU: mark as recently used
                return _data_cache[file_id]

    # Try to load from disk
    for ext in [".csv", ".parquet", ".pq"]:
        file_path = settings.UPLOAD_DIR / f"{file_id}{ext}"
        if file_path.exists():
            if ext == ".csv":
                df = parse_date_like_columns(pd.read_csv(file_path, parse_dates=True))
            else:
                df = pd.read_parquet(file_path)
            _cache_set(file_id, df)
            return df

    raise HTTPException(status_code=404, detail=f"Data not found: {file_id}")


#: Substrings in a column name that strongly suggest an outcome column.
#: Mirrors the frontend regex in DataUploadSection.tsx::autoDetectColumnRoles
#: (``/sales|target|value|revenue|count|amount/i``) so the upload endpoint's
#: `suggested_role` agrees with the Build page heuristic. L-P3-1: without
#: this list, columns like `refinery_kbd` / `demand_gwh` / `revenue` were
#: tagged `"predictor"` on upload and only re-classified later via
#: ``POST /api/data/roles/{file_id}``.
_OUTCOME_NAME_SUBSTRINGS = (
    "sales",
    "target",
    "revenue",
    "count",
    "amount",
    "demand",
    "kbd",  # refinery_kbd (barrels/day) + similar energy KPIs
    "gwh",  # gas_demand_gwh etc.
    "mwh",
    "kwh",
    "consumption",
    "volume",
    "price",
    "cost",
    "profit",
    "margin",
    "yield",
    "passengers",
)


def _is_outcome_name(col_lower: str) -> bool:
    """Return True if ``col_lower`` matches the shared outcome heuristic.

    Combines (a) the legacy exact-match list (`y`, `target`, `outcome`, ...)
    with (b) a substring search over ``_OUTCOME_NAME_SUBSTRINGS`` so
    domain-specific names like ``refinery_kbd`` / ``gas_demand_gwh`` get
    flagged on upload rather than waiting for the roles re-inference. The
    "value" substring isn't reused from the frontend — it's too common and
    would over-match (e.g. ``value_id``) in the backend path.
    """
    if col_lower in {"y", "target", "outcome", "value", "passengers"}:
        return True
    return any(token in col_lower for token in _OUTCOME_NAME_SUBSTRINGS)


def _analyze_columns(df: pd.DataFrame) -> List[ColumnInfo]:
    """Analyze DataFrame columns and suggest roles."""
    columns = []

    for col in df.columns:
        dtype = str(df[col].dtype)
        nullable = df[col].isna().any()
        unique_count = df[col].nunique()
        sample_values = df[col].dropna().head(5).tolist()

        # Suggest role based on column name and type
        suggested_role = None
        col_lower = col.lower()

        # A numeric column is never a date axis, whatever its name (lead_time,
        # candidate_score): only datetimes and date-named text qualify.
        if pd.api.types.is_datetime64_any_dtype(df[col]) or (
            is_date_like_name(col) and not pd.api.types.is_numeric_dtype(df[col])
        ):
            suggested_role = "date"
        elif _is_outcome_name(col_lower) and pd.api.types.is_numeric_dtype(df[col]):
            # L-P3-1: only tag as outcome when the dtype can actually serve as
            # a target (numeric). A string column named "revenue_label" would
            # otherwise be mis-flagged.
            suggested_role = "outcome"
        elif col_lower in ["id", "index", "key"]:
            suggested_role = "id"
        elif col_lower in [
            "group", "region", "category", "segment", "country", "state",
            "city", "store", "location", "site", "branch", "department",
            "product", "item", "ticker", "symbol", "entity", "unit",
            "province", "district", "zone", "area", "market", "channel",
        ]:
            suggested_role = "group"
        elif pd.api.types.is_numeric_dtype(df[col]):
            suggested_role = "predictor"
        elif unique_count < 20:
            suggested_role = "predictor"

        columns.append(
            ColumnInfo(
                name=col,
                dtype=dtype,
                nullable=nullable,
                unique_count=unique_count,
                sample_values=sample_values,
                suggested_role=suggested_role,
            )
        )

    return columns


# ============================================================================
# Time Series Decomposition (GAP-D8)
# ============================================================================


class DecomposeRequest(BaseModel):
    """Request for time series decomposition."""
    file_id: str
    date_col: str
    value_col: str
    period: Optional[int] = None
    model: str = "additive"
    group_col: Optional[str] = None
    group_val: Optional[str] = None


class DecomposeResponse(BaseModel):
    """Response with decomposition components."""
    dates: List[str]
    observed: List[Optional[float]]
    trend: List[Optional[float]]
    seasonal: List[Optional[float]]
    residual: List[Optional[float]]
    period: int


@router.post("/decompose", response_model=DecomposeResponse)
async def decompose_series(request: DecomposeRequest) -> DecomposeResponse:
    """
    Decompose a time series into trend, seasonal, and residual components.

    Uses statsmodels seasonal_decompose with automatic period detection
    via FFT periodogram if period is not provided.
    """
    from statsmodels.tsa.seasonal import seasonal_decompose

    df = _get_data(request.file_id)

    # Validate columns exist
    if request.date_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Date column '{request.date_col}' not found")
    if request.value_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Value column '{request.value_col}' not found")

    # Filter by group if specified
    if request.group_col and request.group_val:
        if request.group_col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Group column '{request.group_col}' not found")
        df = df[df[request.group_col].astype(str) == request.group_val]
        if len(df) == 0:
            raise HTTPException(status_code=400, detail=f"No data for group '{request.group_val}'")

    # Sort by date and prepare series
    df_sorted = df.copy()
    df_sorted[request.date_col] = pd.to_datetime(df_sorted[request.date_col])
    df_sorted = df_sorted.sort_values(request.date_col).reset_index(drop=True)
    df_sorted = df_sorted.set_index(request.date_col)

    series = df_sorted[request.value_col].dropna()

    if len(series) < 4:
        raise HTTPException(status_code=400, detail="Need at least 4 observations for decomposition")

    # Detect period if not provided
    period = request.period
    if period is None:
        period = _detect_period(series)

    # Ensure period is valid
    if period < 2:
        period = 2
    if period > len(series) // 2:
        period = max(2, len(series) // 2)

    # Validate model type
    model_type = request.model.lower()
    if model_type not in ("additive", "multiplicative"):
        raise HTTPException(status_code=400, detail=f"Invalid model type: {request.model}. Use 'additive' or 'multiplicative'.")

    # For multiplicative model, all values must be positive
    if model_type == "multiplicative" and (series <= 0).any():
        model_type = "additive"
        logger.warning("Switched to additive model because series contains non-positive values")

    try:
        result = seasonal_decompose(
            series,
            model=model_type,
            period=period,
            extrapolate_trend="freq",
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Decomposition failed: {str(e)}")

    # Convert to lists, replacing NaN with None
    def _to_list(arr):
        return [None if (v is None or (isinstance(v, float) and np.isnan(v))) else float(v) for v in arr]

    dates = [d.isoformat() for d in result.observed.index]

    return DecomposeResponse(
        dates=dates,
        observed=_to_list(result.observed.values),
        trend=_to_list(result.trend.values),
        seasonal=_to_list(result.seasonal.values),
        residual=_to_list(result.resid.values),
        period=period,
    )


def _detect_period(series: pd.Series) -> int:
    """Auto-detect seasonal period using FFT periodogram.

    Examines the power spectrum of the series and picks the period
    corresponding to the strongest peak (excluding the DC component).
    Falls back to trying common periods [7, 12, 52, 365].
    """
    try:
        values = series.values.astype(float)
        # Remove mean to focus on oscillations
        values = values - np.mean(values)
        n = len(values)

        if n < 6:
            return 2

        # FFT
        fft_vals = np.fft.rfft(values)
        power = np.abs(fft_vals) ** 2

        # Skip DC component (index 0) and Nyquist
        if len(power) < 3:
            return 2

        # Find peak frequency (skip index 0)
        peak_idx = np.argmax(power[1:]) + 1
        if peak_idx == 0:
            return 12

        detected_period = int(round(n / peak_idx))

        # Clamp to reasonable range
        if detected_period < 2:
            detected_period = 2
        if detected_period > n // 2:
            detected_period = max(2, n // 2)

        return detected_period

    except Exception:
        # Fallback: try common periods and pick best
        common_periods = [7, 12, 52, 365]
        valid = [p for p in common_periods if p < len(series) // 2]
        return valid[0] if valid else 2


# ============================================================================
# Data Quality Check (GAP-D9)
# ============================================================================


class QualityRequest(BaseModel):
    """Request for data quality analysis."""
    file_id: str
    date_col: Optional[str] = None
    value_col: Optional[str] = None
    group_col: Optional[str] = None
    group_val: Optional[str] = None


class QualityColumnInfo(BaseModel):
    """Per-column quality information."""
    column: str
    dtype: str
    missing_pct: float
    outlier_count: int
    is_zero_variance: bool
    is_high_cardinality: bool
    severity: str  # "ok", "warning", "critical"
    # M5: when a group column is declared, report outlier counts per group
    # so a single global count doesn't wash out regime-shifted panels.
    per_group_outliers: Optional[Dict[str, int]] = None


class SuggestedStep(BaseModel):
    """Suggested recipe step for data quality issue."""
    step: str
    reason: str


class DateGapInfo(BaseModel):
    """Information about gaps in a date column."""
    n_gaps: int
    expected_freq: Optional[str] = None
    gap_locations: List[str]


class QualityResponse(BaseModel):
    """Response with data quality analysis."""
    columns: List[QualityColumnInfo]
    suggested_steps: List[SuggestedStep]
    overall_score: float
    date_gaps: Optional[DateGapInfo] = None


@router.post("/quality", response_model=QualityResponse)
async def check_data_quality(request: QualityRequest) -> QualityResponse:
    """
    Analyze data quality and suggest preprocessing steps.

    Checks each column for missing values, outliers, zero variance,
    and high cardinality. Returns per-column severity and suggested
    recipe steps to address identified issues.
    """
    df = _get_data(request.file_id)

    # Filter by group if specified
    if request.group_col and request.group_val:
        if request.group_col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Group column '{request.group_col}' not found")
        df = df[df[request.group_col].astype(str) == request.group_val]

    n_rows = len(df)

    if n_rows == 0:
        raise HTTPException(status_code=400, detail="Dataset is empty")

    quality_columns = []
    suggested_steps = []
    severity_scores = []  # 1.0 for ok, 0.5 for warning, 0.0 for critical

    # Track which suggestions have been made to avoid duplicates
    suggested_types = set()

    for col in df.columns:
        col_series = df[col]
        dtype_str = str(col_series.dtype)

        # Missing percentage
        missing_pct = float(col_series.isna().mean() * 100)

        # Outlier count (IQR method, numeric only)
        n_outliers = 0
        per_group_outliers: Optional[Dict[str, int]] = None
        if pd.api.types.is_numeric_dtype(col_series):
            clean = col_series.dropna()
            if len(clean) > 0:
                q1 = clean.quantile(0.25)
                q3 = clean.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    lower_bound = q1 - 1.5 * iqr
                    upper_bound = q3 + 1.5 * iqr
                    n_outliers = int(((clean < lower_bound) | (clean > upper_bound)).sum())

            # M5: compute outliers per group when a group column is declared
            # (and we aren't already pre-filtered by a single group_val).
            if (
                request.group_col
                and request.group_col in df.columns
                and not request.group_val
                and col != request.group_col
            ):
                per_group_outliers = {}
                for gval, gdf in df.groupby(request.group_col, observed=True):
                    g_clean = gdf[col].dropna()
                    if len(g_clean) == 0:
                        per_group_outliers[str(gval)] = 0
                        continue
                    gq1 = g_clean.quantile(0.25)
                    gq3 = g_clean.quantile(0.75)
                    giqr = gq3 - gq1
                    if giqr <= 0:
                        per_group_outliers[str(gval)] = 0
                        continue
                    g_lower = gq1 - 1.5 * giqr
                    g_upper = gq3 + 1.5 * giqr
                    per_group_outliers[str(gval)] = int(
                        ((g_clean < g_lower) | (g_clean > g_upper)).sum()
                    )

        # Zero variance
        is_zero_variance = False
        if pd.api.types.is_numeric_dtype(col_series):
            std = col_series.dropna().std()
            is_zero_variance = std == 0 if not np.isnan(std) else True

        # High cardinality
        is_high_cardinality = False
        if col_series.dtype == object or str(col_series.dtype) == "category":
            is_high_cardinality = col_series.nunique() > 50

        # Determine severity
        if missing_pct > 20 or is_zero_variance:
            severity = "critical"
            severity_scores.append(0.0)
        elif missing_pct > 5 or is_high_cardinality or (n_outliers > n_rows * 0.05):
            severity = "warning"
            severity_scores.append(0.5)
        else:
            severity = "ok"
            severity_scores.append(1.0)

        quality_columns.append(QualityColumnInfo(
            column=col,
            dtype=dtype_str,
            missing_pct=round(missing_pct, 2),
            outlier_count=n_outliers,
            is_zero_variance=is_zero_variance,
            is_high_cardinality=is_high_cardinality,
            severity=severity,
            per_group_outliers=per_group_outliers,
        ))

        # Suggest steps based on issues
        if missing_pct > 5 and pd.api.types.is_numeric_dtype(col_series):
            if "step_impute_knn" not in suggested_types:
                suggested_steps.append(SuggestedStep(
                    step="step_impute_knn",
                    reason=f"Column '{col}' has {missing_pct:.1f}% missing numeric values",
                ))
                suggested_types.add("step_impute_knn")

        if missing_pct > 0 and "step_indicate_na" not in suggested_types:
            suggested_steps.append(SuggestedStep(
                step="step_indicate_na",
                reason=f"Column '{col}' has {missing_pct:.1f}% missing values - create indicator columns",
            ))
            suggested_types.add("step_indicate_na")

        if is_zero_variance and "step_zv" not in suggested_types:
            suggested_steps.append(SuggestedStep(
                step="step_zv",
                reason=f"Column '{col}' has zero variance",
            ))
            suggested_types.add("step_zv")

        if is_high_cardinality and "step_other" not in suggested_types:
            suggested_steps.append(SuggestedStep(
                step="step_other",
                reason=f"Column '{col}' has high cardinality ({col_series.nunique()} unique values)",
            ))
            suggested_types.add("step_other")

        if n_outliers > n_rows * 0.05 and "step_outlier_filter" not in suggested_types:
            suggested_steps.append(SuggestedStep(
                step="step_outlier_filter",
                reason=f"Column '{col}' has {n_outliers} outliers ({n_outliers/n_rows*100:.1f}% of rows)",
            ))
            suggested_types.add("step_outlier_filter")

    # Detect date gaps if date_col is provided
    date_gaps = None
    if request.date_col and request.date_col in df.columns:
        date_gaps = _detect_date_gaps(df, request.date_col)

    # Overall quality score (0-100)
    overall_score = round(np.mean(severity_scores) * 100, 1) if severity_scores else 100.0

    return QualityResponse(
        columns=quality_columns,
        suggested_steps=suggested_steps,
        overall_score=overall_score,
        date_gaps=date_gaps,
    )


def _detect_date_gaps(df: pd.DataFrame, date_col: str, freq_override: Optional[str] = None) -> Optional[DateGapInfo]:
    """Detect irregular time gaps in a date column, respecting data frequency."""
    try:
        # Deduplicate dates (panel data has multiple rows per date from groups)
        dates = pd.to_datetime(df[date_col]).dropna().drop_duplicates().sort_values().reset_index(drop=True)
        if len(dates) < 3:
            return None

        # Compute diffs in days for frequency classification
        diffs = dates.diff().dropna()
        if len(diffs) == 0:
            return None
        median_days = diffs.dt.total_seconds().median() / 86400.0

        # Frequency → gap threshold lookup
        _freq_thresholds = {
            "daily": 3, "business-daily": 5, "weekly": 10, "bi-weekly": 21,
            "monthly": 45, "quarterly": 120, "yearly": 400,
        }

        # Classify frequency and set appropriate gap threshold (in days)
        if freq_override and freq_override.lower() in _freq_thresholds:
            # User override takes precedence
            freq_label = freq_override.lower()
        elif median_days <= 2:
            freq_label = "daily"
        elif median_days <= 6:
            freq_label = "business-daily"
        elif median_days <= 10:
            freq_label = "weekly"
        elif median_days <= 18:
            freq_label = "bi-weekly"
        elif median_days <= 45:
            freq_label = "monthly"
        elif median_days <= 120:
            freq_label = "quarterly"
        else:
            freq_label = "yearly"

        gap_threshold = _freq_thresholds.get(freq_label, 3)

        # Find gaps exceeding the frequency-appropriate threshold
        diff_days = diffs.dt.total_seconds() / 86400.0
        gap_mask = diff_days > gap_threshold
        n_gaps = int(gap_mask.sum())

        gap_locations = []
        if n_gaps > 0:
            gap_indices = dates.index[1:][gap_mask.values]
            gap_locations = [str(dates.loc[idx]) for idx in gap_indices[:20]]

        return DateGapInfo(
            n_gaps=n_gaps,
            expected_freq=freq_label,
            gap_locations=gap_locations,
        )
    except Exception as e:
        logger.warning(f"Date gap detection failed: {e}")
        return None


# ============================================================================
# Statistical Tests (EDA Parity)
# ============================================================================


class StatisticalTestsRequest(BaseModel):
    """Request for statistical tests on a feature column."""
    file_id: str
    feature_col: str
    target_col: Optional[str] = None
    test_categories: List[str] = ["distribution", "stationarity", "autocorrelation"]
    max_lags: int = 12
    group_col: Optional[str] = None
    group_val: Optional[str] = None
    calculate_all_vif: bool = False


class TestResult(BaseModel):
    """A single test result row for display."""
    category: str
    test: str
    statistic: Optional[float] = None
    p_value: Optional[float] = None
    result: str  # traffic light icon
    interpretation: str
    color: str  # "green", "yellow", "red", "gray"


class CategorySummary(BaseModel):
    """Summary for a test category with worst-wins color."""
    category: str
    color: str  # worst color across tests in this category
    pass_count: int
    fail_count: int
    total: int


class VIFResult(BaseModel):
    """VIF result for a single feature."""
    feature: str
    vif: Optional[float] = None
    interpretation: str
    color: str


class StatisticalTestsResponse(BaseModel):
    """Response with statistical test results."""
    results: List[TestResult]
    summary: List[CategorySummary]
    vif_all: Optional[List[VIFResult]] = None


@router.post("/statistical-tests", response_model=StatisticalTestsResponse)
async def run_stat_tests(request: StatisticalTestsRequest) -> StatisticalTestsResponse:
    """
    Run statistical tests on a feature column.

    Supports distribution (Shapiro-Wilk, skewness, kurtosis),
    stationarity (ADF, KPSS), autocorrelation (Ljung-Box),
    relationship (Pearson, Spearman, Granger), and multicollinearity (VIF).
    Returns traffic-light colored results and per-category summaries.
    """
    from py_visualize.dash.utils.statistical_tests import (
        run_statistical_tests,
        format_test_results_for_display,
        calculate_all_vif,
    )

    df = _get_data(request.file_id)

    # Filter by group if specified (same pattern as decompose/quality)
    if request.group_col and request.group_val:
        if request.group_col not in df.columns:
            raise HTTPException(status_code=400, detail=f"Group column '{request.group_col}' not found")
        df = df[df[request.group_col].astype(str) == request.group_val]
        if len(df) == 0:
            raise HTTPException(status_code=400, detail=f"No data for group '{request.group_val}'")

    # Validate feature column exists
    if request.feature_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Feature column '{request.feature_col}' not found")

    # Validate target column if provided
    if request.target_col and request.target_col not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{request.target_col}' not found")

    # Run statistical tests
    try:
        raw_results = run_statistical_tests(
            df=df,
            feature_col=request.feature_col,
            target_col=request.target_col,
            test_categories=request.test_categories,
            max_lags=request.max_lags,
        )
    except Exception as e:
        logger.error(f"Statistical tests failed: {e}")
        raise HTTPException(status_code=500, detail=f"Statistical tests failed: {str(e)}")

    # Check for error from run_statistical_tests
    if "error" in raw_results:
        raise HTTPException(status_code=400, detail=raw_results["error"])

    # Format for display
    flat_rows = format_test_results_for_display(raw_results)

    # Convert to Pydantic TestResult objects
    results = []
    for row in flat_rows:
        stat_val = row.get("statistic")
        p_val = row.get("p_value")
        results.append(TestResult(
            category=row.get("category", ""),
            test=row.get("test", ""),
            statistic=round(float(stat_val), 4) if stat_val is not None and not (isinstance(stat_val, float) and np.isnan(stat_val)) else None,
            p_value=round(float(p_val), 4) if p_val is not None and not isinstance(p_val, str) and not (isinstance(p_val, float) and np.isnan(p_val)) else None,
            result=row.get("result", ""),
            interpretation=row.get("interpretation", ""),
            color=row.get("color", "gray"),
        ))

    # Build per-category summaries with worst-wins logic
    COLOR_ORDER = {"red": 0, "yellow": 1, "green": 2, "gray": 3}
    category_map: Dict[str, list] = {}
    for r in results:
        category_map.setdefault(r.category, []).append(r)

    summary = []
    for cat, cat_results in category_map.items():
        pass_count = sum(1 for r in cat_results if r.color == "green")
        fail_count = sum(1 for r in cat_results if r.color == "red")
        # Worst-wins: pick the color with the lowest order value
        worst_color = min(
            (r.color for r in cat_results),
            key=lambda c: COLOR_ORDER.get(c, 3),
        )
        summary.append(CategorySummary(
            category=cat,
            color=worst_color,
            pass_count=pass_count,
            fail_count=fail_count,
            total=len(cat_results),
        ))

    # Calculate VIF for all features if requested
    vif_all = None
    if request.calculate_all_vif:
        try:
            vif_df = calculate_all_vif(df)
            if not vif_df.empty:
                vif_all = [
                    VIFResult(
                        feature=row["feature"],
                        vif=round(float(row["vif"]), 2) if row["vif"] is not None and not (isinstance(row["vif"], float) and np.isnan(row["vif"])) else None,
                        interpretation=row.get("interpretation", ""),
                        color=row.get("color", "gray"),
                    )
                    for _, row in vif_df.iterrows()
                ]
        except Exception as e:
            logger.warning(f"VIF calculation failed: {e}")

    return StatisticalTestsResponse(
        results=results,
        summary=summary,
        vif_all=vif_all,
    )


# ============================================================================
# Correlation Heatmap (Part 1c)
# ============================================================================


class CorrelationResponse(BaseModel):
    """Response with correlation matrix data."""
    columns: List[str]
    matrix: List[List[Optional[float]]]


@router.get("/correlations/{file_id}", response_model=CorrelationResponse)
async def get_correlations(file_id: str) -> CorrelationResponse:
    """
    Get correlation matrix for numeric columns.

    Returns a symmetric matrix of Pearson correlation coefficients
    for all numeric columns in the dataset.
    """
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)

    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        raise HTTPException(
            status_code=400,
            detail="Need at least 2 numeric columns for correlation matrix"
        )

    # Limit to 50 columns to avoid massive response
    if numeric_df.shape[1] > 50:
        numeric_df = numeric_df.iloc[:, :50]

    corr = numeric_df.corr()

    # Replace NaN with None for JSON serialization
    matrix = []
    for _, row in corr.iterrows():
        matrix.append([
            None if (v is None or (isinstance(v, float) and np.isnan(v))) else round(float(v), 4)
            for v in row.values
        ])

    return CorrelationResponse(
        columns=list(corr.columns),
        matrix=matrix,
    )


# ============================================================================
# Data Validation Warnings (Part 1d)
# ============================================================================


class ValidationWarning(BaseModel):
    """A single data validation warning."""
    category: str  # "missing", "date_gaps", "group_imbalance", "constant", "high_cardinality", "outliers"
    severity: str  # "info", "warning", "critical"
    column: Optional[str] = None
    message: str
    detail: Optional[str] = None


class ValidationResponse(BaseModel):
    """Response with data validation warnings."""
    file_id: str
    warnings: List[ValidationWarning]
    warning_count: int
    critical_count: int
    overall_status: str  # "pass", "warning", "critical"


def _repeated_dates_warning(
    df: pd.DataFrame,
    date: Optional[str],
    group: Optional[str],
    vintage: Optional[str],
) -> Optional[ValidationWarning]:
    """Warn when one observation date sits on more than one row.

    Rows are compared within the group column and the vintage column when
    those are set, so a panel with its group column chosen, or a table of
    revisions with its vintage column chosen, raises nothing. Rows with no
    date are left out.
    """
    if not date or date not in df.columns:
        return None
    has_group = bool(group) and group in df.columns and group != date
    has_vintage = bool(vintage) and vintage in df.columns and vintage not in (date, group)
    keys = [date]
    if has_group:
        keys.append(group)
    if has_vintage:
        keys.append(vintage)
    dated = df.loc[df[date].notna(), keys]
    repeated_rows = dated[dated.duplicated(keep=False)]
    if repeated_rows.empty:
        return None
    n_keys = int(len(repeated_rows.drop_duplicates()))
    n_rows = int(len(repeated_rows))
    dates_word = "observation date appears" if n_keys == 1 else "observation dates appear"
    if has_group and has_vintage:
        scope = " within the same group and vintage"
        advice = (
            "These rows share a group, an observation date and a vintage, so they look like "
            "duplicates. Check the file, or choose a different group column."
        )
    elif has_group:
        scope = " within the same group"
        advice = (
            "If the file holds revisions of the same dates, set a vintage column. "
            "Otherwise choose a group column that separates every series."
        )
    elif has_vintage:
        scope = " with the same vintage"
        advice = "If the file holds several series, set a group column."
    else:
        scope = ""
        advice = (
            "The file may hold several series or several revisions of the same dates. "
            "Set a group column for several series, or a vintage column for revisions."
        )
    return ValidationWarning(
        category="repeated_dates",
        severity="warning",
        column=date,
        message=f"{n_keys} {dates_word} on more than one row{scope} ({n_rows} rows)",
        detail=(
            f"{advice} A time series model fitted on these rows counts every repeat "
            "as a separate observation."
        ),
    )


@router.get("/validate/{file_id}", response_model=ValidationResponse)
async def validate_data(
    file_id: str,
    target: Optional[str] = Query(default=None, description="Target/outcome column name"),
    date: Optional[str] = Query(default=None, description="Date column name"),
    group: Optional[str] = Query(default=None, description="Group column name"),
    vintage: Optional[str] = Query(default=None, description="Vintage (as-of) column name"),
) -> ValidationResponse:
    """
    Validate data and return warnings about potential issues.

    Checks:
    - Repeated dates: an observation date on more than one row of the same
      group and vintage (a panel or a table of revisions read as one series)
    - Missing values: columns with >10% NaN
    - Date gaps: gaps in date sequence per group
    - Group imbalance: groups with <10% of max group size
    - Constant columns: zero variance
    - High cardinality: string columns with >100 unique values
    - Outliers: numeric columns with >5% IQR outliers
    """
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)
    n_rows = len(df)
    warnings = []

    if n_rows == 0:
        raise HTTPException(status_code=400, detail="Dataset is empty")

    # 1. Missing values
    for col in df.columns:
        missing_pct = float(df[col].isna().mean() * 100)
        if missing_pct > 10:
            severity = "critical" if missing_pct > 30 else "warning"
            warnings.append(ValidationWarning(
                category="missing",
                severity=severity,
                column=col,
                message=f"{missing_pct:.1f}% missing values",
                detail=f"Column '{col}' has {int(df[col].isna().sum())} missing values out of {n_rows} rows.",
            ))

    # 2. Target column checks
    if target and target in df.columns:
        target_missing = float(df[target].isna().mean() * 100)
        if target_missing > 0:
            nan_count = int(df[target].isna().sum())
            detail_parts = [f"{nan_count} missing values in target column."]

            # Check for trailing NaN pattern (common in time series)
            if date and date in df.columns:
                try:
                    max_actual_date = df.loc[df[target].notna(), date].max()
                    trailing_count = int((df[date] > max_actual_date).sum())
                    scattered_count = nan_count - trailing_count
                    if trailing_count > 0:
                        detail_parts.append(
                            f"{trailing_count} are trailing (beyond {max_actual_date})."
                        )
                    if scattered_count > 0:
                        detail_parts.append(
                            f"{scattered_count} are scattered historical gaps."
                        )
                except Exception:
                    pass  # date comparison may fail for non-datetime types

            detail_parts.append(
                "Use NaN handling options in the Data tab to address this before modeling."
            )

            warnings.append(ValidationWarning(
                category="missing",
                severity="critical" if target_missing > 5 else "warning",
                column=target,
                message=f"Target column has {target_missing:.1f}% missing values ({nan_count} rows)",
                detail=" ".join(detail_parts),
            ))

        # Check target variance
        if pd.api.types.is_numeric_dtype(df[target]):
            target_std = df[target].dropna().std()
            if target_std == 0:
                warnings.append(ValidationWarning(
                    category="constant",
                    severity="critical",
                    column=target,
                    message="Target column has zero variance",
                    detail="The target variable has the same value for all rows. Modeling will fail.",
                ))

    # 3. Date gaps
    if date and date in df.columns:
        gap_info = _detect_date_gaps(df, date)
        if gap_info and gap_info.n_gaps > 0:
            severity = "critical" if gap_info.n_gaps > 10 else "warning"
            freq_str = f" (expected frequency: {gap_info.expected_freq})" if gap_info.expected_freq else ""
            warnings.append(ValidationWarning(
                category="date_gaps",
                severity=severity,
                column=date,
                message=f"{gap_info.n_gaps} gap(s) in date sequence{freq_str}",
                detail=f"First gaps at: {', '.join(gap_info.gap_locations[:5])}",
            ))

    # 3b. Repeated observation dates
    repeated = _repeated_dates_warning(df, date, group, vintage)
    if repeated is not None:
        warnings.append(repeated)

    # 4. Group imbalance
    if group and group in df.columns:
        group_counts = df[group].value_counts()
        max_count = group_counts.max()
        min_count = group_counts.min()
        if max_count > 0 and min_count < max_count * 0.1:
            small_groups = group_counts[group_counts < max_count * 0.1]
            warnings.append(ValidationWarning(
                category="group_imbalance",
                severity="warning",
                column=group,
                message=f"{len(small_groups)} groups have <10% of largest group size",
                detail=f"Smallest groups: {', '.join(f'{g} ({c})' for g, c in small_groups.head(5).items())}. "
                       f"Largest group has {max_count} rows.",
            ))

    # 5. Constant columns
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            col_std = df[col].dropna().std()
            if col_std == 0 and col != target:
                warnings.append(ValidationWarning(
                    category="constant",
                    severity="warning",
                    column=col,
                    message="Zero variance (constant column)",
                    detail=f"Column '{col}' has the same value for all rows. Consider removing it.",
                ))

    # 6. High cardinality
    for col in df.columns:
        if df[col].dtype == object or str(df[col].dtype) == "category":
            n_unique = df[col].nunique()
            if n_unique > 100:
                warnings.append(ValidationWarning(
                    category="high_cardinality",
                    severity="warning",
                    column=col,
                    message=f"{n_unique} unique values",
                    detail=f"High cardinality categorical columns may cause issues with one-hot encoding. "
                           f"Consider using step_other() to collapse rare categories.",
                ))

    # 7. Outliers in numeric columns
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]) and col != target:
            clean = df[col].dropna()
            if len(clean) > 10:
                q1 = clean.quantile(0.25)
                q3 = clean.quantile(0.75)
                iqr = q3 - q1
                if iqr > 0:
                    n_outliers = int(((clean < q1 - 1.5 * iqr) | (clean > q3 + 1.5 * iqr)).sum())
                    pct = n_outliers / len(clean) * 100
                    if pct > 5:
                        warnings.append(ValidationWarning(
                            category="outliers",
                            severity="warning" if pct < 15 else "critical",
                            column=col,
                            message=f"{pct:.1f}% outliers ({n_outliers} rows)",
                            detail=f"Values outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] range.",
                        ))

    # Compute counts
    critical_count = sum(1 for w in warnings if w.severity == "critical")
    warning_count = sum(1 for w in warnings if w.severity == "warning")

    if critical_count > 0:
        overall = "critical"
    elif warning_count > 0:
        overall = "warning"
    else:
        overall = "pass"

    return ValidationResponse(
        file_id=file_id,
        warnings=warnings,
        warning_count=warning_count,
        critical_count=critical_count,
        overall_status=overall,
    )


@router.get("/nan-stats/{file_id}")
async def get_nan_stats(
    file_id: str,
    target: str,
    date: Optional[str] = Query(default=None, description="Date column name"),
    group: Optional[str] = Query(default=None, description="Group column name"),
):
    """Get detailed NaN statistics for the target column.

    Returns total NaN count, trailing vs scattered breakdown,
    max actual date, and optionally per-group stats.
    """
    validate_safe_id(file_id, "file_id")
    df = _get_data(file_id)

    if target not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{target}' not found")

    total_rows = len(df)
    nan_count = int(df[target].isna().sum())
    non_nan_count = total_rows - nan_count

    result = {
        "total_rows": total_rows,
        "nan_count": nan_count,
        "non_nan_count": non_nan_count,
        "nan_pct": round(nan_count / total_rows * 100, 2) if total_rows > 0 else 0,
        "trailing_nan_count": 0,
        "scattered_nan_count": nan_count,
        "max_actual_date": None,
        "per_group": None,
    }

    # Break down trailing vs scattered NaN
    if date and date in df.columns and nan_count > 0:
        try:
            max_actual_date = df.loc[df[target].notna(), date].max()
            trailing_count = int((df[date] > max_actual_date).sum())
            result["trailing_nan_count"] = trailing_count
            result["scattered_nan_count"] = nan_count - trailing_count
            result["max_actual_date"] = str(max_actual_date)
        except Exception:
            pass  # date comparison may fail for non-datetime types

    # Per-group breakdown
    if group and group in df.columns and nan_count > 0:
        group_stats = []
        for g, gdf in df.groupby(group):
            g_total = len(gdf)
            g_nan = int(gdf[target].isna().sum())
            g_trailing = 0
            g_max_date = None
            if date and date in gdf.columns and g_nan > 0:
                try:
                    g_max_date = gdf.loc[gdf[target].notna(), date].max()
                    g_trailing = int((gdf[date] > g_max_date).sum())
                    g_max_date = str(g_max_date)
                except Exception:
                    pass
            group_stats.append({
                "group": str(g),
                "total_rows": g_total,
                "nan_count": g_nan,
                "trailing_nan_count": g_trailing,
                "scattered_nan_count": g_nan - g_trailing,
                "max_actual_date": g_max_date,
            })
        result["per_group"] = group_stats

    return result


# ============================================================================
# Partial Residuals
# ============================================================================


class PartialResidualsRequest(BaseModel):
    """Request for partial residual computation."""
    file_id: str
    model_result_id: str  # job_id for loading results
    feature_col: str
    model_id: Optional[str] = None  # specific model within results
    group: Optional[str] = None


class PartialResidualsResponse(BaseModel):
    """Response with partial residual data for plotting."""
    feature_values: List[float]
    partial_residuals: List[float]
    fitted_line: List[float]
    feature_col: str
    n_points: int


@router.post("/partial-residuals", response_model=PartialResidualsResponse)
async def compute_partial_residuals(request: PartialResidualsRequest) -> PartialResidualsResponse:
    """
    Compute partial residuals for a given feature column.

    Partial residuals = residuals + feature_effect, where feature_effect
    comes from model coefficients if available, else OLS fallback.
    This allows visualizing the relationship between a predictor and
    the outcome after accounting for other predictors.
    """
    from api.routes.results import _load_results

    # Load results
    results = _load_results(request.model_result_id)
    outputs = results.get("outputs", [])
    coefficients = results.get("coefficients", [])

    if not outputs:
        raise HTTPException(status_code=404, detail="No model outputs available")

    # Determine model_id to filter by
    model_id = request.model_id
    if not model_id:
        # Use first available model
        model_ids = set()
        for o in outputs:
            mid = o.get("model_id") or o.get("wflow_id")
            if mid:
                model_ids.add(mid)
        model_id = next(iter(model_ids)) if model_ids else None

    # Filter outputs by model
    if model_id:
        model_outputs = [
            o for o in outputs
            if o.get("model_id") == model_id or o.get("wflow_id") == model_id
        ]
    else:
        model_outputs = outputs

    if request.group:
        model_outputs = [o for o in model_outputs if o.get("group") == request.group]

    if not model_outputs:
        raise HTTPException(status_code=404, detail=f"No outputs found for model '{model_id}'")

    # Build DataFrame from outputs
    df_outputs = pd.DataFrame(model_outputs)

    # Extract residuals
    resid_col = None
    for col in ["residuals", "residual", ".resid"]:
        if col in df_outputs.columns:
            resid_col = col
            break

    if resid_col is None:
        # Compute residuals from actual - predicted
        actual_col = None
        for col in ["actual", ".actual", "y", "outcome"]:
            if col in df_outputs.columns:
                actual_col = col
                break

        pred_col = None
        for col in [".pred", "pred", "fitted", ".fitted"]:
            if col in df_outputs.columns:
                pred_col = col
                break

        if actual_col and pred_col:
            df_outputs["_residuals"] = df_outputs[actual_col].astype(float) - df_outputs[pred_col].astype(float)
            resid_col = "_residuals"
        else:
            raise HTTPException(
                status_code=400,
                detail="Cannot compute residuals: no residual, actual, or prediction columns found in outputs"
            )

    # Get feature values - either from outputs or from original data
    feature_col = request.feature_col
    if feature_col not in df_outputs.columns:
        # Try loading original data
        try:
            df_original = _get_data(request.file_id)
            if feature_col not in df_original.columns:
                raise HTTPException(
                    status_code=400,
                    detail=f"Feature column '{feature_col}' not found in data or model outputs"
                )
            # Align by index - take matching number of rows
            n = min(len(df_outputs), len(df_original))
            feature_values = df_original[feature_col].iloc[:n].values
            residuals = df_outputs[resid_col].iloc[:n].values
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Cannot load feature data: {str(e)}")
    else:
        feature_values = df_outputs[feature_col].values
        residuals = df_outputs[resid_col].values

    # Clean NaN
    mask = ~(np.isnan(feature_values.astype(float)) | np.isnan(residuals.astype(float)))
    feature_values = feature_values[mask].astype(float)
    residuals = residuals[mask].astype(float)

    if len(feature_values) < 3:
        raise HTTPException(
            status_code=400,
            detail="Insufficient data points for partial residuals (need at least 3)"
        )

    # Get coefficient for this feature
    coef_value = None
    if model_id and coefficients:
        model_coefs = [
            c for c in coefficients
            if c.get("model_id") == model_id or c.get("wflow_id") == model_id
        ]
        if request.group:
            model_coefs = [c for c in model_coefs if c.get("group") == request.group]

        for c in model_coefs:
            term = c.get("term", c.get("variable", ""))
            if term == feature_col:
                coef_value = c.get("estimate", c.get("coefficient"))
                break

    if coef_value is not None:
        # Partial residuals = residuals + coef * feature_value
        feature_effect = float(coef_value) * feature_values
    else:
        # OLS fallback: regress feature on residuals to estimate effect
        from scipy.stats import linregress
        slope, intercept, _, _, _ = linregress(feature_values, residuals)
        feature_effect = slope * feature_values

    partial_resid = residuals + feature_effect

    # Compute fitted line (linear fit through partial residuals)
    from scipy.stats import linregress as lr
    slope_fit, intercept_fit, _, _, _ = lr(feature_values, partial_resid)

    # Sort by feature values for clean line
    sort_idx = np.argsort(feature_values)
    feature_sorted = feature_values[sort_idx]
    partial_sorted = partial_resid[sort_idx]
    fitted_line = intercept_fit + slope_fit * feature_sorted

    return PartialResidualsResponse(
        feature_values=[float(v) for v in feature_sorted],
        partial_residuals=[float(v) for v in partial_sorted],
        fitted_line=[float(v) for v in fitted_line],
        feature_col=feature_col,
        n_points=len(feature_sorted),
    )


# ============================================================================
# Forecast Components
# ============================================================================


class ForecastComponentsRequest(BaseModel):
    """Request for forecast component extraction."""
    file_id: str
    model_result_id: str  # job_id for loading results
    model_id: Optional[str] = None  # specific model within results
    group: Optional[str] = None


class ForecastComponentsResponse(BaseModel):
    """Response with forecast component data for plotting."""
    dates: List[Optional[str]]
    components: Dict[str, List[Optional[float]]]
    model_id: Optional[str] = None
    n_points: int = 0


@router.post("/forecast-components", response_model=ForecastComponentsResponse)
async def get_forecast_components(request: ForecastComponentsRequest) -> ForecastComponentsResponse:
    """
    Extract forecast components from model results.

    For time series models (ARIMA, Prophet, ETS, STL): extracts trend, seasonal, residual.
    For general models: extracts actual, fitted, residual.
    """
    from api.routes.results import _load_results

    results = _load_results(request.model_result_id)
    outputs = results.get("outputs", [])

    if not outputs:
        raise HTTPException(status_code=404, detail="No model outputs available")

    # Determine model_id to filter by
    model_id = request.model_id
    if not model_id:
        model_ids = set()
        for o in outputs:
            mid = o.get("model_id") or o.get("wflow_id")
            if mid:
                model_ids.add(mid)
        model_id = next(iter(model_ids)) if model_ids else None

    # Filter outputs by model
    if model_id:
        model_outputs = [
            o for o in outputs
            if o.get("model_id") == model_id or o.get("wflow_id") == model_id
        ]
    else:
        model_outputs = outputs

    if request.group:
        model_outputs = [o for o in model_outputs if o.get("group") == request.group]

    if not model_outputs:
        raise HTTPException(status_code=404, detail=f"No outputs found for model '{model_id}'")

    # Extract dates
    dates: List[Optional[str]] = []
    for row in model_outputs:
        date_val = row.get("date")
        dates.append(str(date_val) if date_val is not None else None)

    # Try to extract model-native components (trend, seasonal, residual)
    components: Dict[str, List[Optional[float]]] = {}

    # Check for TS-specific component columns
    ts_component_cols = {
        "trend": ["trend", ".trend", "trend_component"],
        "seasonal": ["seasonal", ".seasonal", "season", "seasonal_component"],
        "residual": ["residuals", "residual", ".resid", "remainder"],
    }

    sample_row = model_outputs[0] if model_outputs else {}
    has_ts_components = False

    for comp_name, possible_cols in ts_component_cols.items():
        for col in possible_cols:
            if col in sample_row:
                values = []
                for row in model_outputs:
                    val = row.get(col)
                    if val is not None and not (isinstance(val, float) and np.isnan(val)):
                        values.append(float(val))
                    else:
                        values.append(None)
                components[comp_name] = values
                has_ts_components = True
                break

    # Fallback: actual/fitted/residual decomposition for general models
    if not has_ts_components:
        # Extract actual values
        for col in ["actual", ".actual", "y", "outcome"]:
            if col in sample_row:
                components["actual"] = [
                    float(row.get(col)) if row.get(col) is not None
                    and not (isinstance(row.get(col), float) and np.isnan(row.get(col)))
                    else None
                    for row in model_outputs
                ]
                break

        # Extract fitted/predicted values
        for col in [".pred", "pred", "fitted", ".fitted"]:
            if col in sample_row:
                components["fitted"] = [
                    float(row.get(col)) if row.get(col) is not None
                    and not (isinstance(row.get(col), float) and np.isnan(row.get(col)))
                    else None
                    for row in model_outputs
                ]
                break

        # Extract or compute residuals
        for col in ["residuals", "residual", ".resid"]:
            if col in sample_row:
                components["residual"] = [
                    float(row.get(col)) if row.get(col) is not None
                    and not (isinstance(row.get(col), float) and np.isnan(row.get(col)))
                    else None
                    for row in model_outputs
                ]
                break

        # Compute residuals if not present but actual + fitted are
        if "residual" not in components and "actual" in components and "fitted" in components:
            components["residual"] = [
                round(a - f, 6) if a is not None and f is not None else None
                for a, f in zip(components["actual"], components["fitted"])
            ]

    if not components:
        raise HTTPException(
            status_code=404,
            detail="No forecast components available. Model outputs lack actual, fitted, or component columns."
        )

    return ForecastComponentsResponse(
        dates=dates,
        components=components,
        model_id=model_id,
        n_points=len(dates),
    )


# ============================================================================
# Quantile Scatter (EDA)
# ============================================================================


class QuantileScatterRequest(BaseModel):
    """Request for quantile-stratified scatter plot data."""
    file_id: str
    x_col: str
    y_col: str
    n_quantiles: int = 4
    group_col: Optional[str] = None


@router.post("/quantile_scatter")
async def quantile_scatter(request: QuantileScatterRequest) -> Dict[str, Any]:
    """
    Return scatter data stratified by response-quantile group.

    Assigns each row to a quantile bin of y_col and returns per-point
    x/y values with quantile labels plus per-quantile summary statistics.
    """
    df = _get_data(request.file_id)

    if request.x_col not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"x_col '{request.x_col}' not found. Available: {list(df.columns)}",
        )
    if request.y_col not in df.columns:
        raise HTTPException(
            status_code=400,
            detail=f"y_col '{request.y_col}' not found. Available: {list(df.columns)}",
        )

    n = request.n_quantiles
    if n < 2 or n > 20:
        raise HTTPException(status_code=400, detail="n_quantiles must be between 2 and 20")

    labels = [f"Q{i + 1} ({int(i / n * 100)}-{int((i + 1) / n * 100)}%)" for i in range(n)]

    df_work = df.copy()

    # Filter by group if provided
    if request.group_col and request.group_col in df_work.columns:
        df_work = df_work.dropna(subset=[request.group_col])

    try:
        df_work["_quantile_group"] = pd.qcut(
            df_work[request.y_col], q=n, labels=labels, duplicates="drop"
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Cannot create {n} quantile bins: {exc}")

    points = []
    for _, row in df_work.iterrows():
        x_val = row[request.x_col]
        y_val = row[request.y_col]
        q_label = str(row["_quantile_group"])
        points.append(
            {
                "x": float(x_val) if pd.notna(x_val) else None,
                "y": float(y_val) if pd.notna(y_val) else None,
                "quantile": q_label,
                "quantile_index": labels.index(q_label) if q_label in labels else 0,
            }
        )

    stats_per_quantile = []
    for label in df_work["_quantile_group"].cat.categories:
        subset = df_work[df_work["_quantile_group"] == label]
        x_mean = subset[request.x_col].mean()
        y_mean = subset[request.y_col].mean()
        stats_per_quantile.append(
            {
                "label": str(label),
                "n": len(subset),
                "x_mean": round(float(x_mean), 4) if pd.notna(x_mean) else None,
                "y_mean": round(float(y_mean), 4) if pd.notna(y_mean) else None,
            }
        )

    return {
        "points": points,
        "quantile_labels": [str(lbl) for lbl in df_work["_quantile_group"].cat.categories],
        "stats_per_quantile": stats_per_quantile,
    }
