# Backend Security Audit — react-dashboard/backend/

**Scope**: react-dashboard/backend/ only  
**Threat model**: Single developer / small team laptop connected to a corporate LAN; no authentication layer; all endpoints publicly reachable within the LAN.  
**Audit date**: 2026-05-26

---

## FINDING B-1: API Binds to 0.0.0.0 — Reachable on Corporate LAN

**Severity**: HIGH  
**File**: `react-dashboard/backend/config.py:17`  
**Scenario**: With `API_HOST = "0.0.0.0"` (previous default), any device on the same corporate LAN as the developer's laptop can reach every API endpoint on port 8000 — including the execute endpoint, file uploads, and bulk-delete. No authentication is required, so an attacker merely needs local network access. On an office network this is a non-trivial population.  
**Status**: FIXED — changed default to `"127.0.0.1"` in `config.py`. Override to `0.0.0.0` only when running behind a reverse proxy or inside Docker. Set `API_HOST=0.0.0.0` in `.env` if broader binding is genuinely required.

---

## FINDING B-2: /docs and /redoc Exposed When DEBUG=False

**Severity**: MEDIUM  
**File**: `react-dashboard/backend/main.py:88-94`  
**Scenario**: FastAPI auto-mounts interactive Swagger UI at `/docs` and ReDoc at `/redoc` regardless of `DEBUG` mode. These pages expose the full API schema, all endpoint signatures, request/response models, and allow any user with LAN access to interactively call every endpoint from a browser. This significantly lowers the bar for reconnaissance.  
**Status**: FIXED — `docs_url`, `redoc_url`, and `openapi_url` are now set to `None` when `settings.DEBUG` is `False`. The root `/` endpoint no longer advertises these URLs in production mode.

---

## FINDING B-3: Upload Endpoint Does Not Validate Content-Type Header

**Severity**: LOW  
**File**: `react-dashboard/backend/api/routes/data.py:134-225`  
**Scenario**: The `POST /api/data/upload` handler validates file extension (`.csv`, `.parquet`, `.pq`) and max file size but does not reject requests that supply a mismatched `Content-Type` header (e.g. `application/x-executable`). A spoofed `content-length` header combined with a valid extension could theoretically sneak past the early-exit size check. No direct exploit path because the content is subsequently parsed by pandas (which would fail), but a malicious CSV could trigger a pandas or numpy parsing bug.  
**Status**: RECIPE

```
# In upload_file(), after the file_ext check, add:
ALLOWED_CONTENT_TYPES = {
    "text/csv", "application/csv", "text/plain",
    "application/octet-stream",          # many HTTP clients use this for binary
    "application/vnd.apache.parquet",
}
declared = (file.content_type or "").split(";")[0].strip().lower()
if declared and declared not in ALLOWED_CONTENT_TYPES:
    raise HTTPException(
        status_code=415,
        detail=f"Unsupported media type '{declared}'. Upload CSV or Parquet files."
    )
```
Note: `application/octet-stream` must be allowed because many upload clients (including browser `FormData`) send it for binary files. Rejecting it would break Parquet uploads.

---

## FINDING B-4: Unauthenticated Bulk Delete Has No Rate Limit

**Severity**: HIGH  
**File**: `react-dashboard/backend/api/routes/data.py:99-131`  
**Scenario**: `DELETE /api/data/uploads?prefix=<string>` deletes every upload whose original filename starts with the given prefix. The empty-prefix guard is in place (returns 400), so a full wipe via `prefix=""` is blocked. However, any LAN user can delete all uploads for a given user's filename prefix (which may be guessable or discoverable from `/api/data/datasets`). The endpoint is not rate-limited — an attacker could loop with single-character prefixes (`a`, `b`, …) to enumerate and delete all uploads with minimal effort. There is no authentication guard.  
**Status**: RECIPE

```
# 1. Add rate limit decorator (same pattern as /workflow/run):
from slowapi import Limiter
from slowapi.util import get_remote_address
limiter = Limiter(key_func=get_remote_address)

@router.delete("/uploads")
@limiter.limit("5/minute")
async def bulk_delete_uploads(request: Request, prefix: str = Query(...)) -> dict:
    ...

# 2. Longer term: require an explicit confirm=true query param as a second
#    safety gate before any deletion, or move to authenticated sessions.
```

---

## FINDING B-5: forecast.py Missing validate_safe_id and validate_path_within_directory

**Severity**: HIGH  
**File**: `react-dashboard/backend/api/routes/forecast.py:121-138` and `:425-446`  
**Scenario**: `_load_results(job_id)` constructs `RESULTS_DIR / f"{job_id}.json"` and `_try_forecast_from_pkl(job_id)` constructs `RESULTS_DIR / f"{job_id}_fitted.pkl"` without first calling `validate_safe_id` or `validate_path_within_directory`. A crafted `workflow_id` like `"../../../etc/passwd"` passed via `POST /api/forecast/generate` (body field `workflow_id`) could escape `RESULTS_DIR` and attempt to read an arbitrary file. While `os.path.join`/`Path /` with an absolute component would silently replace the base, a relative traversal like `"..%2F..%2Fsecrets"` URL-decoded by the framework would pass straight through to `open()`.  
**Status**: FIXED — added `validate_safe_id` and `validate_path_within_directory` to both `_load_results` and `_try_forecast_from_pkl`. Import of both helpers added to `forecast.py`.

---

## FINDING B-6: backtest.py Missing validate_safe_id Across Four Functions

**Severity**: HIGH  
**File**: `react-dashboard/backend/api/routes/backtest.py`  
**Scenario (a)**: `_load_fitted_workflow(workflow_id)` at line 257 builds `RESULTS_DIR / f"{workflow_id}_fitted.pkl"` with no ID validation. A caller-supplied `workflow_id` of `"../../../../home/user/.ssh/id_rsa"` (after URL-decoding) could trigger `joblib.load` on an attacker-placed or arbitrary file — `joblib.load` is functionally equivalent to `pickle.load` and executes arbitrary Python on deserialization.  
**Scenario (b)**: Route handlers `get_backtest_results`, `get_drift_analysis`, `get_backtest_visualization`, and `delete_backtest` accept `backtest_id` from the URL path without calling `validate_safe_id`, allowing dot-dot sequences to reach `_load_backtest` which opens `_BACKTEST_DIR / f"{backtest_id}_meta.json"`.  
**Status**: FIXED — added `from api.validation import validate_safe_id, validate_path_within_directory` import; added `validate_safe_id` + `validate_path_within_directory` to `_load_fitted_workflow`; added `validate_safe_id(backtest_id, ...)` at the top of all four route handlers.

---

## FINDING B-7: story.py Route Handlers Missing validate_safe_id on story_id

**Severity**: MEDIUM  
**File**: `react-dashboard/backend/api/routes/story.py` — eight route handlers  
**Scenario**: Nine route handlers that accept `story_id` as a path parameter (`/summary`, `/features`, `/relationships`, `/interactions`, `/mechanism`, `/feature-stories`, `/causal-classification`, `/key-ranges`, and `DELETE /delete/{story_id}`, `GET /{story_id}/export/{format}`) perform `_stories[story_id]` or `_get_or_create_story(story_id)` without first validating the ID format. A crafted `story_id` containing `..` or `/` characters could not escape the in-memory dict (dict keys are just strings), but the `export` handler calls `validate_path_within_directory(exports_dir / safe_filename, settings.RESULTS_DIR)` after the lookup — a story_id containing a null byte or embedded newline could produce unexpected behaviour in the filename construction. More critically, the export handler re-uses `story_id` directly in the output filename and passes it to `story_obj.export_report()`, which may touch the filesystem.  
**Status**: FIXED — added `validate_safe_id(story_id, "story_id")` at the top of all affected handlers.

---

## FINDING B-8: sample-datasets/{name}/load Path Traversal in data.py

**Severity**: HIGH  
**File**: `react-dashboard/backend/api/routes/data.py:577-610`  
**Scenario**: `POST /api/data/sample-datasets/{name}/load` constructs `sample_dir / f"{name}.csv"` and reads it with `pd.read_csv`. If `name` is `"../../config"`, the resolved path becomes `react-dashboard/backend/config.py` (or similar), leaking the file content as a CSV parse result — or triggering a pandas parse error that leaks the first line of the file in the error message (B-9 below). There was no `validate_safe_id` or `validate_path_within_directory` call.  
**Status**: FIXED — added `validate_safe_id(name, "name")` and a `validate_path_within_directory(csv_path, sample_dir)` guard before any file open.

---

## FINDING B-9: Bare `except Exception as e: raise HTTPException(detail=str(e))` Leaks Internal Paths and Tracebacks

**Severity**: MEDIUM  
**File**: Multiple route files — notable instances:
- `react-dashboard/backend/api/routes/backtest.py:623` — `detail=f"Failed to create vintage CV: {str(e)}"`
- `react-dashboard/backend/api/routes/backtest.py:810` — `detail=f"Failed to run backtest: {str(e)}"`
- `react-dashboard/backend/api/routes/story.py:726` — `detail=f"Failed to create story: {str(e)}"`
- `react-dashboard/backend/api/routes/forecast.py:138` — `detail=f"Failed to load results: {e}"`
- `react-dashboard/backend/api/routes/whatif.py:187` — `detail=f"Failed to load fitted workflow: {e}"`
- `react-dashboard/backend/api/routes/results.py:277` — `detail=f"Cannot access results file: {e}"`

**Scenario**: When an exception carries a message that includes a filesystem path (e.g. `FileNotFoundError: [Errno 2] No such file or directory: '/home/matthewdeane/…/results/abc.pkl'`), the full path is returned verbatim to the HTTP client. This discloses the server's real filesystem layout, home directory, and internal directory structure to any LAN user — useful for privilege escalation or targeted attacks.  
**Status**: RECIPE

```python
# Replace bare str(e) in HTTPException details with a fixed message.
# Log the real error at ERROR level for ops, return an opaque message to callers.

# Pattern to apply across all affected files:
except Exception as e:
    logger.error(f"<operation> failed for {some_id}: {e}", exc_info=True)
    raise HTTPException(status_code=500, detail="An internal error occurred.")

# For 404 cases where the ID itself is safe to echo:
except FileNotFoundError:
    raise HTTPException(status_code=404, detail=f"Resource '{safe_id}' not found.")
```

Priority files to fix first (highest leakage risk): `backtest.py`, `forecast.py`, `whatif.py`.

---

## FINDING B-10: Rate Limits Are Per-IP and Insufficient for a Shared NAT

**Severity**: LOW  
**File**: `react-dashboard/backend/config.py:61` — `RATE_LIMIT_EXECUTE: str = "10/minute"`  
**Scenario**: SlowAPI uses `get_remote_address` which reads the client IP. On a corporate LAN with a NAT gateway (or when the front-end and back-end share the same machine via `127.0.0.1`), all requests may originate from the same IP. A single user can hit the 10/minute execute limit but then wait 60 seconds and retry indefinitely — sufficient to monopolise the 4-worker thread pool if each workflow takes >6 seconds. More critically, on a loopback deployment all localhost traffic shares one IP bucket, so the rate limit has no effect at all.  
**Status**: RECIPE

```
# Option A: tighten execute limit and widen to include more operations
RATE_LIMIT_EXECUTE = "5/minute"   # or lower
RATE_LIMIT_GENERAL = "60/minute"

# Option B: add a concurrent-job cap inside _execute_workflow():
MAX_CONCURRENT_JOBS = 2
running = sum(1 for j in _jobs.values() if j["status"] == "running")
if running >= MAX_CONCURRENT_JOBS:
    raise HTTPException(status_code=429, detail="Too many concurrent jobs. Try again shortly.")
```

---

## FINDING B-11: CORS allow_credentials=True with Localhost-Only Origins Is Acceptable, but Env Override Could Introduce Wildcard

**Severity**: LOW  
**File**: `react-dashboard/backend/config.py:22-33`, `main.py:106-112`  
**Scenario**: `CORS_ORIGINS` defaults to localhost variants only (no corporate domain), and `allow_credentials=True` is required for session cookies if those are ever added. However, pydantic-settings parses `CORS_ORIGINS` from the environment variable as a JSON list. If a developer sets `CORS_ORIGINS=["*"]` in `.env`, the middleware would accept `*` combined with credentials — which modern browsers reject — but a permissive HTTP client would see no restriction. No `*` is in the default list; risk is only from misconfiguration.  
**Status**: RECIPE

```python
# Add a startup validation in config.py Settings.model_post_init (or lifespan):
if "*" in settings.CORS_ORIGINS:
    import warnings
    warnings.warn(
        "CORS_ORIGINS contains '*' — this is insecure when allow_credentials=True. "
        "Specify explicit origins instead.",
        stacklevel=2,
    )
    # In production (DEBUG=False), refuse to start:
    if not settings.DEBUG:
        raise RuntimeError("Wildcard CORS origin is not permitted in production.")
```

---

## Summary Table

| Finding ID | Severity | File(s) | Status |
|------------|----------|---------|--------|
| B-1 | HIGH | `config.py:17` | FIXED |
| B-2 | MEDIUM | `main.py:88-94` | FIXED |
| B-3 | LOW | `api/routes/data.py:134` | RECIPE |
| B-4 | HIGH | `api/routes/data.py:99` | RECIPE |
| B-5 | HIGH | `api/routes/forecast.py:121,425` | FIXED |
| B-6 | HIGH | `api/routes/backtest.py:257,820,927,1061,1249` | FIXED |
| B-7 | MEDIUM | `api/routes/story.py` (9 handlers) | FIXED |
| B-8 | HIGH | `api/routes/data.py:577` | FIXED |
| B-9 | MEDIUM | `backtest.py`, `forecast.py`, `whatif.py`, `results.py`, `story.py` | RECIPE |
| B-10 | LOW | `config.py:61` | RECIPE |
| B-11 | LOW | `config.py:22`, `main.py:106` | RECIPE |

**Findings fixed directly**: B-1, B-2, B-5, B-6, B-7, B-8 (6 findings)  
**Findings requiring recipe**: B-3, B-4, B-9, B-10, B-11 (5 findings)  

**Files modified**:
- `react-dashboard/backend/config.py`
- `react-dashboard/backend/main.py`
- `react-dashboard/backend/api/routes/forecast.py`
- `react-dashboard/backend/api/routes/backtest.py`
- `react-dashboard/backend/api/routes/story.py`
- `react-dashboard/backend/api/routes/data.py`
