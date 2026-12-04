# React Dashboard Guide

**py-tidymodels Spatial Hub — first-session walkthrough**

**Last Updated:** 2026-09-15
**Audience:** Users who want a no-code interface for building and analysing py-tidymodels workflows
**Prerequisites:** py-tidymodels installed; Node.js 18+ for the frontend
**Live Space:** [helwyr55/py-tidymodels-dashboard](https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard)

Companion textbook page (library parity, API map, HF deploy mechanics):
[`textbook/textbook/quickstart/REACT_DASHBOARD_STUDIO.md`](../textbook/textbook/quickstart/REACT_DASHBOARD_STUDIO.md).
Both files treat **Spatial Hub at `/`** as the default shell.

---

## Table of Contents

1. [Overview](#overview)
2. [Starting the Dashboard](#starting-the-dashboard)
3. [First session on Spatial Hub](#first-session-on-spatial-hub)
4. [Spatial Hub stations](#spatial-hub-stations)
5. [Classic Studio (opt-in)](#classic-studio-opt-in)
6. [Workflow Builder](#workflow-builder)
7. [Result stations](#result-stations)
8. [What-If Analysis — Group Context Selector](#what-if-analysis--group-context-selector)
9. [Global Filter System](#global-filter-system)
10. [Configuration Reference](#configuration-reference)
11. [Deployment Notes](#deployment-notes)
12. [Security Defaults](#security-defaults)
13. [Troubleshooting](#troubleshooting)

---

## Overview

The React dashboard (`react-dashboard/`) wraps the py-tidymodels pipeline in a
browser UI. It does not reimplement models: a missing catalog entry fails rather
than inventing a result.

**Spatial Hub is the default shell.** Opening `http://localhost:5173/` — or the
production Space `/` — lands on the 3D **Mission Overview**. From there you
launch stations (Data, Build, Explore, then result surfaces). Classic Studio
(`/classic`, `/workflow/*`, `/dashboard/*`, `/exploration`) is an opt-in
sidebar layout that mounts the **same** feature tabs. Prefer Hub for new work.
VERNIER / Calibrated Bench labels are retired; Hub remains the default (this
is not a switch to institutional/front-office chrome).

![Default shell is Spatial Hub at /. Classic /classic and /workflow/* mount the same tabs behind a sidebar — opt-in only. VERNIER / Calibrated Bench stay retired.](../textbook/textbook/images/quickstart/qs_hub_vs_classic.png)

When the current Hub Build config is valid, Mission Overview's **Run workflow**
button executes immediately via the same `useRunExecution` owner and
`POST /api/workflow/run` path as Build (no second config). Incomplete config
steers to the Build station. Live progress feeds the planet, Run telemetry,
and Run summary.

- **No Python required** to run experiments — configure and execute workflows in
  the browser.
- **Real-time feedback** — execution status streams back via polling with
  exponential back-off (1 s → 5 s).
- **Persistent state** — Zustand stores persist workflow config and results
  across reloads. Hub and Classic share those stores.
- **Shared filter context** — changing a group or date filter in any result
  station updates the others.

**Technology stack:**

| Layer | Technology |
|-------|-----------|
| Frontend | React 18, Vite, TypeScript, Tailwind CSS |
| State | Zustand (persisted; no TanStack Query) |
| Charts | Plotly.js (react-plotly.js) |
| Backend | FastAPI (Python 3.10+), routes under `/api` (`API_PREFIX` is `/api`) |
| Auth | On a public bind, API key required for writes **and** for data/results reads. Localhost stays open unless a key is set. |

---

## Starting the Dashboard

Open two terminals from the project root:

```bash title="Two terminals: uvicorn then npm run dev"
# Terminal 1 — backend
cd react-dashboard/backend
source ../../py-tidymodels2/bin/activate
uvicorn main:app --reload --port 8000
# → API available at http://localhost:8000
# → /docs only available when DEBUG=True in .env

# Terminal 2 — frontend
cd react-dashboard/frontend
npm install       # first time only
npm run dev
# → Spatial Hub at http://localhost:5173/
```

The frontend proxies all `/api` requests to `http://localhost:8000` via Vite's
`server.proxy` config — no `.env.local` needed in development.

The first page is **Spatial Hub** (`/`), not Classic Studio. The header reads
`Tidymodels Studio · Spatial Hub`. A **← Classic** link in that header is the
opt-in path to `/workflow/data`.

Do **not** bookmark `/workflow/build` as the home page. That is the secondary
shell.

---

## First session on Spatial Hub

This is the path a first visit should follow. Hub always opens on Mission
Overview (the planet, telemetry board, workflow pipeline, and station cards).
Reloading mid-task returns you to Overview; the last station is one click away.

![First Hub session: Data → Build → Run workflow (or Build Execute) → Models / Forecast un-dim. Both CTAs POST /api/workflow/run.](../textbook/textbook/images/quickstart/qs_first_session.png)

1. **Open `/`.** Confirm the Mission Overview — not a left sidebar of Workflow /
   Exploration / Dashboard.
2. **Start with data** (primary CTA) launches the **Data** station. Upload a CSV
   or Parquet file. Optional SQL ingest loads a local DuckDB table named `data`
   (remote URLs are blocked).
3. **Build a workflow** (or the **Build** station card) opens the unified
   builder: formula, recipe palette, model, split, optional formula search,
   execute.
4. **Run from the shell or from Build.** After the config is valid, return to
   Mission Overview and click **Run workflow** (DASH-SHELL-RUN), or stay in
   Build and click **Execute Workflow**. Both use `POST /api/workflow/run`.
   When the job finishes, Models / Compare / Forecast (and the other Analyze
   stations) un-dim on the Overview. There is no automatic jump to a Classic
   `/dashboard/*` URL. Incomplete config does not run — it steers you to Build.
5. **Back to hub**, then launch **Models** (fitted vs actual, residuals,
   coefficients), **Forecast** (`WorkflowFit.forecast(horizon=)`), or another
   Analyze station.
6. **⌘K** / **Ctrl-K** opens the Hub command palette (jump to a station without
   the grid).

Result stations stay dimmed until a run has produced output. That is expected
on a first visit — Data and Build are the only stations you need before a run.

---

## Spatial Hub stations

Hub is a navigation overlay, not a second app. Each station mounts the same
feature tab Classic uses (`preview-orbital/sections.ts` → `src/features/**`).

Stations are grouped into four bands:

| Group | Station | What it opens |
|-------|---------|----------------|
| Workflow | **Data** | CSV / Parquet upload, roles, SQL ingest |
| Workflow | **Build** | Unified workflow builder (recipe, model, split, tune, execute) |
| Explore | **Explore** | Series EDA on the uploaded file |
| Explore | **Feature Selection** | Which columns each selection step keeps |
| Explore | **Recipes** | Recipe grids and templates |
| Models | **Models** | Per-model forecasts, residuals, coefficients |
| Models | **Compare** | Side-by-side metrics. The leaderboard (Pareto, desirability) is this station |
| Models | **Forecast** | h-step `WorkflowFit.forecast(horizon=)` via `/api/forecast/*` |
| Models | **Backtest** | `VintageCV` folds and the drift summary |
| Models | **Explain** | SHAP, PDP / ICE / ALE, and the story |
| Analyze | **Tuning** | Grid / random / Bayes / racing / SA / genetic results |
| Analyze | **What-If** | Scenario sliders (`/api/whatif`) |
| Analyze | **Optimise** | Search inputs on a fitted model by calling predict |
| Analyze | **Reconcile** | Hierarchical coherence + `NestedWorkflowFit.reconcile()` |
| Analyze | **Reports** | `py_story` (`ModelStory`) plus Governance |
| Analyze | **Signals** | Fair value against the forward curve |
| Analyze | **Experiments** | Stored runs. Reopen loads one and opens Compare |

That is 17 stations, the same list as `STATION_META` in
`react-dashboard/frontend/src/preview-orbital/variations/hub/stationMeta.ts`.
Causal Studio and Monitoring are not stations: no `/api/causal` route and no
monitoring route are mounted. Use `py_causal` and `build_monitoring_snapshot`
from Python or MCP. ACF, PACF, lag coverage and `profile_panel` stay library
and MCP helpers.

![Spatial Hub station map (teaching diagram, not a product screenshot): 17 stations in Workflow, Explore, Models and Analyze. The leaderboard is inside Compare.](../textbook/textbook/images/quickstart/qs_hub_stations.png)

Aliases: `/` and `/orbital-app` both render Hub. Classic header has a
**Spatial Hub** link back to `/orbital-app`.

---

## Classic Studio (opt-in)

Use Classic when you want the older sidebar. It is not the default and is not
the production Space home.

| Path | What you get |
|------|----------------|
| `/classic` | Classic App alias |
| `/workflow/data` | Data upload (same component as Hub **Data**) |
| `/workflow/build` | Unified builder (same as Hub **Build**) |
| `/exploration` | EDA (same as Hub **Explore**) |
| `/dashboard/*` | Result tabs (details, comparison, forecast, causal, monitoring, …) |

The Classic header **Spatial Hub** link is a full-page navigation (the shell is
chosen once at load from the pathname, not by in-app routing). Hub's
**← Classic** link lands on `/workflow/data`.

Classic still groups surfaces as three sidebar sections (`navigationStore.ts`):

1. **Workflow** — Data, Build & Execute
2. **Exploration** — Explore
3. **Dashboard** — result tabs

If a screenshot or older note shows that sidebar as the first page after
`npm run dev`, it is stale. `npm run dev` opens Hub.

---

## Workflow Builder

Launch **Build** from the Hub (or, only if you opted into Classic, open
`/workflow/build`). Work through the sections top-to-bottom:

### 1. Data Source

Upload a CSV or Parquet file. The backend stores it in `UPLOAD_DIR` and detects
column types automatically. The frontend shows a column preview and suggests a
target column.

### 2. Formula

Select the target column and choose how to specify predictors:

| Mode | When to use |
|------|-------------|
| `y ~ .` | Include all non-datetime predictors |
| `y ~ x1 + x2` | Explicit predictor list |
| `y ~ . - x3` | All except named columns |

### 3. Recipe Steps

Add optional preprocessing steps from the step palette. Steps execute in the
order shown. Catalog defaults are `all_numeric_predictors` (outcome excluded).
Time-series templates set `columns: 'all_numeric'` so lags hit the target in
the multivariate case too. Common choices:

| Step | Purpose |
|------|---------|
| `step_lag` | Add lag features (e.g., lags=[1, 7, 14]) |
| `step_rolling` | Rolling mean/std windows (`stats=["mean"]`) |
| `step_normalize` | Z-score normalisation |
| `step_dummy` | One-hot encode categoricals |
| `step_naomit` | Drop rows with NaN after lag creation |

### 4. Model

Choose a model from the dropdown (all 57 specs are listed, including deprecated
`sarimax_reg`). Configure hyperparameters in the panel that expands below. To
tune hyperparameters, set any parameter to `tune()` — this unlocks the Tuning
station.

### 5. Formula search (optional)

The Build panel's Formula search calls library `iterative_search` via
`/api/formula-search/*`. Resamples are `time_series_cv(date_column=, initial=,
assess=, slice_limit=)` when a date column is set; otherwise `vfold_cv`. Do
**not** call `/api/iteration/*` — those routes were removed 2026-07-28.

### 6. Fit Method

| Method | Description |
|--------|-------------|
| **Standard** | Single train/test split |
| **Nested** | One model per group (panel/grouped data) |
| **Global** | All groups pooled, single model |

For Nested and Global fits, select the `group_column` from the detected
categorical columns. Nested fits default `per_group_prep=True` and skip groups
smaller than `min_group_size=30` unless `allow_pooled_fallback=True`.

### 7. Execute

From **Build**, click **Execute Workflow**. From **Mission Overview**, click
**Run workflow** once the store config is valid (same job). The backend runs
`POST /api/workflow/run` and writes results to `RESULTS_DIR`. The frontend
polls for completion. On Hub, stay in Build or return to Overview and launch a
result station — the app does not redirect you to `/dashboard/details`.

---

## Result stations

These are the Hub Analyze / Models cards (Classic dashboard tabs). They need a
live `jobId`.

### Models (Model Details)

- **Forecast plot** — actuals, fitted, predictions with optional conformal intervals
- **Residual diagnostics** — 2×2 grid (residuals vs fitted, Q-Q, time, histogram)
- **Coefficients table** — sortable; includes std_error, p_value, and CI bounds where available
- **Model stats** — RMSE, MAE, MAPE, R², train vs test split

Use the **model selector** at the top to switch between models if multiple were fitted.

### Compare / Tuning / Backtest

- **Compare** holds the side-by-side metric table and the leaderboard (ranked
  test metrics, Pareto front, desirability).
- **Backtest** is its own station. It runs vintage folds, not a Compare sub-tab.
- **Tuning** is active when at least one parameter was set to `tune()`.

### Forecast

**Forecast** calls `WorkflowFit.forecast(horizon=)` through `/api/forecast/*`.

Causal checks (`balance_check`, `overlap_check`, `estimate_cate`) and
`build_monitoring_snapshot` are library and MCP calls. They do not have Hub
stations.

### What-If / Reconcile / Reports

See [What-If Analysis](#what-if-analysis--group-context-selector) below.
Reconcile uses `NestedWorkflowFit.reconcile(hierarchy, method=MinTrace("ols")|BottomUp()|…)`
— not a `"mint_shrink"` string. Reports wraps `py_story` plus Governance.

---

## What-If Analysis — Group Context Selector

The What-If station lets you drag feature sliders and see how the model's
prediction responds in real time.

### Basic Usage

1. Select a model (defaults to the best non-time-series model, or any available model).
2. Feature sliders appear with defaults set to the training-data median and ranges set to [min, max].
3. Drag any slider — the prediction updates within ~300 ms (debounced).
4. Numeric inputs also accept typed values for precision.

### Group Context (Grouped / Panel Workflows)

For grouped or panel workflows, a **Group Context** dropdown appears above the sliders:

```
Group Context   [ All groups (pooled)  ▼ ]
                  North
                  South
                  East
                  West
```

**What it does:** When a group is selected, the backend filters the training data to that group before computing feature statistics. This means:

- Slider **defaults** (median values) reflect that group's typical feature values.
- Slider **ranges** (min / max) reflect that group's actual data extent.
- The prediction is made in the context of that group's feature distribution.

**Why it matters:** In a panel of retail stores, "North" may have very different average transaction sizes than "South". Using pooled statistics would give misleading defaults and ranges for per-group analysis.

### Cross-Tab Sync

The Group Context selector writes to the shared `groupFilter` in the dashboard Zustand store. Selecting a group in Models (e.g., filtering the forecast plot to "North") automatically pre-selects "North" in the What-If selector, and vice versa.

### API Details

There is no `/api/v1` prefix. The feature metadata endpoint accepts an optional `group_val` parameter:

```
GET /api/whatif/features/{workflow_id}?group_val=North
```

The backend uses a three-tier group column detection strategy:
1. `wf_fit.group_column` / `wf_fit._group_col` / `wf_fit.group_col` attribute
2. Scan object-dtype columns for one that contains the given value
3. Graceful fallback to pooled statistics if group cannot be determined

---

## Global Filter System

All result stations share a persisted filter state (`dashboardFilterStore`). On
Hub the filter/export cluster is on the HUD in **focus** mode (a launched
station), not on Mission Overview.

| Filter | Type | Effect |
|--------|------|--------|
| `selectedModels` | `string[]` | Which model IDs are shown in charts/tables |
| `groupFilter` | `string[]` | Active group(s) for grouped workflows |
| `dateRange` | `[Date, Date] \| null` | Start/end window for time series plots |
| `metricFilter` | `string[]` | Which metrics to include in comparison charts |

Changes propagate immediately to all rendered result stations.

---

## Configuration Reference

### Backend `.env` (optional)

Create `react-dashboard/backend/.env` to override defaults:

```ini title="Backend .env — keep API_HOST on loopback"
# Server
API_HOST=127.0.0.1      # default — do NOT set 0.0.0.0 without a reverse proxy
API_PORT=8000

# Paths
UPLOAD_DIR=data/uploads
RESULTS_DIR=data/results

# Debug (enables /docs, /redoc)
DEBUG=False
```

### Frontend `.env.local` (optional)

Only needed when deploying the frontend separately from the backend:

```ini
VITE_API_URL=https://backend.example.com/api
```

In development (both on localhost), Vite's proxy handles routing and no `.env.local` is required.

### Workflow Execution Options

| Option | Default | Notes |
|--------|---------|-------|
| `per_group_prep` | `True` | Prep the recipe independently per group. Pass `False` only for the faster prep-once path on many-group runs. |
| `cv.enabled` | `False` | Enable cross-validation metrics |
| `cv.include_cv_metrics` | `False` | Include fold-level CV results in comparison tab |
| `n_jobs` | `1` | `-1` = all cores; avoid with 120+ groups (OOM risk) |
| `min_group_size` | `30` | Undersized groups are skipped unless `allow_pooled_fallback=True` |
| `allow_pooled_fallback` | `False` | Leaky pooled-recipe fallback; leave off unless you accept other groups' rows in prep |

---

## Deployment Notes

**Production HuggingFace Space** is
[helwyr55/py-tidymodels-dashboard](https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard).
The Space serves a **prebuilt** `frontend/dist/` with Spatial Hub at `/`. The
Dockerfile does not run `npm run build`. Official path (not `git push` to HF):

```bash
cd react-dashboard/frontend && npm run build && cd -
python react-dashboard/deploy/deploy_to_hf.py --dry-run
python react-dashboard/deploy/deploy_to_hf.py --prune
```

Requires `hf auth login` or `HF_TOKEN`. See `react-dashboard/deploy/README.md`.

For a self-hosted LAN or cloud deploy:

1. Place a reverse proxy (nginx, Caddy) in front of both backend and frontend.
2. Set `API_HOST=127.0.0.1` in `.env` — let the proxy handle external traffic
   (the HF Dockerfile uses `0.0.0.0` because the Space is the public bind).
3. Set `CORS_ORIGINS` to your proxy's domain, not `*`.
4. Do not set `DEBUG=True` — this exposes `/docs` and full stack traces.

---

## Security Defaults

As of v1.0.2, the backend has the following secure defaults:

- `API_HOST=127.0.0.1` locally — not LAN-accessible without explicit configuration
- `/docs`, `/redoc`, `/openapi.json` — suppressed when `DEBUG=False`
- Public bind (`API_HOST=0.0.0.0`) is fail-closed: mutating routes and
  data/results **GET**s require `X-API-Key`. Health, CORS preflight, SPA
  assets, and bundled sample catalogs stay open.
- All file-serving routes validate paths with `validate_safe_id` + `validate_path_within_directory`
- CSP includes `object-src 'none'`, `base-uri 'self'`, `form-action 'self'`

![Auth follows the bind: 127.0.0.1 stays open; a public 0.0.0.0 bind is fail-closed and requires X-API-Key for writes and data/results reads.](../textbook/textbook/images/quickstart/qs_auth_bind.png)

For pre-LAN deployment, follow the full checklist in `docs/security/security-review-2026-05-26.md`.

---

## Troubleshooting

### I opened localhost:5173 and expected the old sidebar

That sidebar is Classic. You are on Spatial Hub (Mission Overview). Use
**Start with data** or **Build a workflow**. **← Classic** is opt-in only.

### Result stations are greyed out

No completed run yet. Finish **Data** → **Build** → **Execute** first. Models /
Analyze cards un-dim when results exist.

### "Backend not available" on Execute

The backend availability check retries on every Execute click — it does not cache failures. If you see this error:

1. Confirm the backend is running: `curl http://localhost:8000/health`
2. Check the backend terminal for startup errors.
3. Verify the port matches (`API_PORT` in `.env` vs Vite proxy config in `vite.config.ts`). Default is **8000**, not 8001.

### Sliders show wrong ranges for a group

Feature metadata is held in the Zustand store after the last fetch. After switching groups, re-open the group selector or reload the tab if ranges look stale.

### "Group column not found" — pooled stats shown

The backend falls back to pooled statistics when it cannot determine the group column. This happens when:
- The workflow was fitted without a `group_column` (standard single-model fit)
- The `group_val` passed does not appear in any object-dtype column

This is expected for non-grouped workflows — the selector is simply hidden in that case.

### Frontend fails to proxy to backend

Check `vite.config.ts`:
```typescript
server: {
  proxy: {
    '/api': 'http://localhost:8000'   // must match backend port
  }
}
```

---

**Related Guides:**
- GETTING_STARTED_GUIDE.md — py-tidymodels Python API overview
- COMPLETE_MODEL_REFERENCE.md — All 64 models with parameter specs
- MLFLOW_INTEGRATION_QUICK_START.md — Tracking experiments alongside the dashboard
- TROUBLESHOOTING_GUIDE.md — Common errors and solutions
- [`REACT_DASHBOARD_STUDIO.md`](../textbook/textbook/quickstart/REACT_DASHBOARD_STUDIO.md) — Studio library-parity companion
