# py-tidymodels Dashboard

Full-stack web app for building, fitting, and exploring py-tidymodels
workflows. FastAPI backend + React/Vite/TypeScript frontend. Designed to
run locally during development and behind an nginx reverse proxy in
production.

## Quick Start

Two terminals, from the repo root:

```bash
# Terminal 1 — backend
cd react-dashboard/backend
uvicorn main:app --reload --port 8000

# Terminal 2 — frontend
cd react-dashboard/frontend
npm install   # first run only
npm run dev   # http://localhost:5173
```

See [`DEPLOYMENT.md`](./DEPLOYMENT.md) for production deployment details.

## API Prefix

The backend exposes all routes under the **`/api`** prefix (unversioned).

- **Current convention:** `/api/data/upload`, `/api/workflow/execute`,
  `/api/models`, etc. Configured via the `API_PREFIX` setting in
  `backend/config.py` (default `"/api"`).
- **Why unversioned today:** py-tidymodels is still pre-1.0. Pinning a
  version number (e.g. `/api/v1`) would force a second-system rewrite of
  every client call site when the library next makes a breaking change.
  Keeping the prefix simple lets us iterate faster.
- **Future plan:** once the Python packages hit 1.0, the dashboard will
  follow by rebasing to `/api/v1/`. That migration will keep the old
  `/api/...` routes live for one minor-version cycle as a compatibility
  alias, with a `Deprecation` header on every legacy response.
- **How to override:** set `API_PREFIX=/api/v1` in `.env`/env vars to
  change the prefix for self-hosted deployments that need versioning
  today. The frontend reads `VITE_API_URL` (default `/api`) — point it
  at the same prefix.

## Architecture

- **Backend** (`backend/`): FastAPI + Starlette. Routes mounted under
  `{API_PREFIX}/<area>`. Business logic lives in
  `services/workflow_executor.py`.
- **Frontend** (`frontend/`): React + Vite + TypeScript + Zustand +
  TanStack Query + Tailwind.
- **Reverse proxy** in production: nginx serves the frontend bundle on
  `:80`/`:443` and forwards `/api/*` to the uvicorn backend.

## Notable Behaviors

- **`per_group_prep` defaults to `True`** in both the frontend store and the backend executor (leak-safe default per the 2026-06-04 policy: each group's recipe is prepped independently so per-group statistics never leak across series). This now matches the library, where both `Workflow.fit_nested()` and `WorkflowSet.fit_nested()` also default `True`. Set it explicitly to `False` for the faster prep-once behaviour on many-group runs.
- **CV metrics are opt-in**: they only run when there are tunable parameters, the `fit_resamples` tuning method is selected, `cv.enabled=True`, or `cv.include_cv_metrics=True`. By default the CV pass is skipped to avoid unnecessary computation.
- **Status polling uses exponential backoff**: the frontend starts polling at 1 s intervals and backs off to a maximum of ~5 s between polls to reduce server load on long-running workflows.
- **Fourier step auto-detects period**: the Fourier recipe step uses the dataset's detected time frequency as the default period, so you rarely need to set it manually.

## Testing

```bash
# Backend (pytest)
cd react-dashboard
python -m pytest tests/ -v

# Frontend (Vitest)
cd react-dashboard/frontend
npm run test

# Browser E2E (Playwright Chromium — boots API + Vite on ports 8010/5174)
cd react-dashboard/frontend
npm run test:e2e:install   # once
npm run test:e2e
```

Playwright specs live in `frontend/e2e/` (NODATE, LAG, RECOMMEND, CANCEL, ITER).
CI hard-fails on regressions via `.github/workflows/dashboard-e2e.yml` and uploads
traces/reports on failure. Firefox/WebKit matrix axes are a follow-up.

## Security & Operations

See [`DEPLOYMENT.md`](./DEPLOYMENT.md) for CORS, CSP, upload limits,
rate limiting, and HTTPS/reverse-proxy guidance.
