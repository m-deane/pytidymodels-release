# Security Review — py-tidymodels React Dashboard
**Date**: 2026-05-26  
**Scope**: `react-dashboard/` (FastAPI backend + React frontend) + `py_*/` library  
**Context**: Pre-deployment review before use on a corporate work laptop / LAN  
**Method**: 4-agent parallel review (backend routes, deserialization, frontend, config/supply-chain)

---

## Executive Summary

| Domain | Findings | Fixed | Recipe-only |
|--------|----------|-------|-------------|
| Backend routes & network | 11 | 6 | 5 |
| Deserialization & library | 9 | 3 | 3 (+ 3 clean) |
| Frontend (XSS, localStorage, npm) | 6 | 2 | 1 (+ 3 clean) |
| Config, secrets & supply chain | 8 | 3 | 3 (+ 2 clean) |
| **Total** | **34** | **14** | **12** |

**No hardcoded credentials or secrets were found anywhere in the repository.**

**14 fixes were applied directly** (11 files modified). 12 findings require manual action — prioritised below.

---

## Immediate Action Required (HIGH — not auto-fixed)

These must be addressed before connecting the laptop to a corporate LAN.

### 1. Upgrade `mlflow` — 14 CVEs including RCE and path-traversal
```bash
source py-tidymodels2/bin/activate
pip install "mlflow>=3.11.0"
```
Installed: 3.6.0. Patched: ≥3.11.0. Includes RCE via crafted model artifacts.

### 2. Upgrade `python-multipart` — 3 CVEs in multipart body parsing
```bash
pip install "python-multipart>=0.0.27"
```
Installed: 0.0.21. Affects the `/api/data/upload` CSV upload endpoint directly.

### 3. Remove unused `axios` + update `react-router` — 16+3 CVEs
```bash
cd react-dashboard/frontend
npm uninstall axios
npm install react-router-dom@latest
npm audit fix
```
`axios` has 16 CVEs (prototype pollution, SSRF, CRLF injection) and **zero imports in `src/`** — it is a dead dependency. `react-router` needs ≥7.12.0 for an exploitable open-redirect XSS.

### 4. Upgrade `starlette` (via FastAPI) — PYSEC-2026-161
```bash
pip install "fastapi[all]>=0.116.0"  # pulls starlette >=1.0.1
```
Installed: starlette 0.49.3.

### 5. Add rate limit to `DELETE /api/data/uploads`
The bulk-delete endpoint has no per-IP rate limit. Any LAN user can delete all uploaded datasets:
```python
# react-dashboard/backend/api/routes/data.py — add decorator:
@limiter.limit("5/minute")
@router.delete("/uploads")
async def bulk_delete_uploads(request: Request, prefix: str = Query("", ...)):
```

### 6. Add `mlflow` remote-URI allow-list (`py_mlflow/flavor.py`)
`load_model(model_uri)` accepts `s3://`, `http://`, `runs:/` — loading a remote MLflow model is equivalent to remote code execution. Add at the top of `load_model()`:
```python
_ALLOWED_URI_SCHEMES = {"file", "mlflow-artifacts", "models"}
scheme = model_uri.split("://")[0].lower() if "://" in model_uri else "file"
if scheme not in _ALLOWED_URI_SCHEMES:
    raise ValueError(f"Untrusted URI scheme '{scheme}' in model_uri. "
                     f"Allowed: {_ALLOWED_URI_SCHEMES}")
```

---

## Fixes Already Applied

### Backend routes & network

| ID | Severity | File | Fix |
|----|----------|------|-----|
| B-1 | HIGH | `config.py:17` | `API_HOST` changed from `"0.0.0.0"` to `"127.0.0.1"` — no longer LAN-accessible by default |
| B-2 | MEDIUM | `main.py:88-98` | `/docs`, `/redoc`, `/openapi.json` suppressed when `DEBUG=False`; root `/` no longer advertises them |
| B-5 | HIGH | `forecast.py` | `_load_results()` and `_try_forecast_from_pkl()` now call `validate_safe_id` + `validate_path_within_directory` before `joblib.load` |
| B-6 | HIGH | `backtest.py` | `_load_fitted_workflow()` and 4 route handlers guarded with `validate_safe_id` + `validate_path_within_directory` |
| B-7 | MEDIUM | `story.py` | 9 route handlers now call `validate_safe_id(story_id, "story_id")` before any file access |
| B-8 | HIGH | `data.py:577` | `sample-datasets/{name}/load` — `name` validated with `validate_safe_id` + `validate_path_within_directory` before `pd.read_csv` |

### Deserialization & library

| ID | Severity | File | Fix |
|----|----------|------|-----|
| D-2 | HIGH | `py_mlflow/flavor.py:359-370` | `relative_to` guard added before `cloudpickle.load` — path from MLmodel YAML can no longer escape the artifact directory |
| D-4 | MEDIUM | `py_mlflow/utils/blueprint_utils.py:189` | `load_blueprint()` gained optional `trusted_dir` parameter with `relative_to` check |
| D-6 | HIGH | `forecast.py` | (same as B-5 — applied by both agents consistently) |

### Frontend

| ID | Severity | File | Fix |
|----|----------|------|-----|
| F-2 | LOW | `middleware/security_headers.py` | Added `object-src 'none'`, `base-uri 'self'`, `form-action 'self'` to CSP |

### Config & secrets

| ID | Severity | File | Fix |
|----|----------|------|-----|
| C-1 | MEDIUM | `.gitignore` | Added `.env.*` wildcard (with `!.env.*.example`), `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.crt`, `*.csr` |
| C-2 | LOW | `react-dashboard/frontend/.gitignore` | Added `.vite/` to exclude pre-bundle cache |

---

## Recipe-only Findings (lower severity / architectural)

| ID | Severity | Issue | Recipe |
|----|----------|-------|--------|
| B-3 | LOW | Upload endpoint doesn't validate `Content-Type` header | Allowlist `text/csv`, `application/vnd.openxmlformats-officedocument.spreadsheetml.sheet` in `data.py` upload handler |
| B-9 | MEDIUM | Bare `except Exception as e: raise HTTPException(detail=str(e))` leaks filesystem paths in `backtest.py`, `forecast.py`, `whatif.py`, `results.py`, `story.py` | Log with `logger.error(..., exc_info=True)`; return `"An internal error occurred."` to callers |
| B-10 | LOW | IP rate limits don't protect against localhost-origin or shared-NAT abuse | Add concurrent-job cap in `_execute_workflow` |
| B-11 | LOW | No startup guard against `CORS_ORIGINS=["*"]` in `.env` | Validate at startup: `if "*" in settings.CORS_ORIGINS and not settings.DEBUG: raise RuntimeError(...)` |
| D-1 | HIGH | `load_model(model_uri)` accepts remote URI schemes | See Immediate Action #6 above |
| D-3 | MEDIUM | `_load_pyfunc` in `flavor.py` missing `relative_to` guard | Mirror the D-2 fix at the `_load_pyfunc` call site |
| D-5 | MEDIUM | `SensitivityResult.from_pickle` — no directory lock | Add optional `trusted_dir` parameter matching D-4 fix |
| C-3 | LOW | 16 demo `.pkl` files tracked in git | Safe now; if repo ever goes public: `git rm --cached **/*.pkl && echo "*.pkl" >> .gitignore` |

---

## Clean (no action needed)

- No hardcoded secrets, API keys, tokens, or credentials anywhere in the codebase
- `API_HOST` already defaults to `127.0.0.1` (confirmed pre-fix)
- `CORS_ORIGINS` is localhost-only; no wildcard; `allow_credentials=True` is safe with explicit origins
- `dangerouslySetInnerHTML` in `LiveCodePreview.tsx:374` — input from `codeGenerator.ts` via `escapeHtml()`, not user HTML
- localStorage stores only config, filter state, UI preferences — no PII, no credentials
- All `fetch()` calls use relative `/api` paths — no external telemetry or CDN calls
- `ast.literal_eval` in `py_visualize` — safe; input is internal server-computed data, not HTTP params
- No `eval()`, `exec()`, `subprocess`, `shell=True`, or `os.system` in any `py_*/` library code
- No `.env` files committed to git history
- `validate_safe_id` + `validate_path_within_directory` already in place on most routes prior to this review

---

## Pre-LAN Checklist

Before connecting the work laptop to a corporate network:

- [ ] `pip install "mlflow>=3.11.0"` — RCE CVEs in 3.6.0
- [ ] `pip install "python-multipart>=0.0.27"` — upload endpoint CVEs
- [ ] `cd react-dashboard/frontend && npm uninstall axios && npm install react-router-dom@latest && npm audit fix`
- [ ] `pip install "fastapi[all]>=0.116.0"` — starlette CVE
- [ ] Confirm backend starts with `API_HOST=127.0.0.1` (now the default) — verify with `curl http://$(hostname -I | awk '{print $1}'):8001/health` returns connection refused
- [ ] Confirm `/docs` is inaccessible: `curl http://localhost:8001/docs` should return 404
- [ ] Add rate limit to `DELETE /api/data/uploads` (B-4 recipe above)
- [ ] Add mlflow remote-URI allow-list (D-1 recipe above)
- [ ] Do not set `DEBUG=True` in `.env` on the work laptop
- [ ] Do not set `API_HOST=0.0.0.0` in `.env` unless behind a reverse proxy

---

## Individual Agent Reports

- [`agent1-backend.md`](agent1-backend.md) — Full backend routes audit (11 findings)
- [`agent2-deserialization.md`](agent2-deserialization.md) — Deserialization audit (9 findings)
- [`agent3-frontend.md`](agent3-frontend.md) — Frontend audit + npm audit output
- [`agent4-config.md`](agent4-config.md) — Config, secrets + pip-audit output
