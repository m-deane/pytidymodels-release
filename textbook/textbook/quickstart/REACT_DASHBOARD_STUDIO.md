# React Tidymodels Studio

**Last updated:** 2026-11-15
**Audience:** Analysts and developers who want a browser GUI over py-tidymodels
**Source:** `react-dashboard/` (not part of the installed Python package)
**Live Space:** [helwyr55/py-tidymodels-dashboard](https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard)

This guide is the textbook companion to Chapter 82 §30.12. It documents the
**React + FastAPI Tidymodels Studio** as it exists in v1.1.0 after the Studio /
MCP work: SQL ingest, server-side EDA, and
governance. Multi-round formula search is a library and MCP feature
(`iterative_search`, `run_formula_search`), not a dashboard panel.

**Spatial Hub is the default shell and the production Space home.**
`http://localhost:5173/` (and [helwyr55/py-tidymodels-dashboard](https://huggingface.co/spaces/helwyr55/py-tidymodels-dashboard)
`/`) opens the 3D Mission Overview. Classic Studio is a secondary sidebar at
`/classic`, `/workflow/*`, `/dashboard/*`, or `/exploration` — do not treat
those paths as the first-session default.

The header palette includes dashboard presets **Dark**, **Light**, and
**BP (pending confirmation)**. BP is a neutral placeholder derived from the
Light preset; the palette is pending confirmation (a token swap in
`react-dashboard/frontend/src/theme/presets.css`, with the same names in
`py_visualize.themes`). The choice persists across reload, and chart colours
follow the active preset.

Hub stations include Forecast, Backtest, Explain, and Optimise. Causal
Studio and Monitoring are not stations and have no mounted backend route
(`main.py`) — see the tab table. Each station mounts the same feature tab
Classic uses; Hub is a shell swap, not a second app.

![Default shell is Spatial Hub at /. Classic /classic and /workflow/* mount the same tabs behind a sidebar — opt-in only. VERNIER / Calibrated Bench stay retired.](../images/quickstart/qs_hub_vs_classic.png)

Operator walkthrough (first session, station table, What-If):
[root `REACT_DASHBOARD_GUIDE.md`](https://github.com/m-deane/py-tidymodels2/blob/main/quickstart/REACT_DASHBOARD_GUIDE.md).

## What the Studio is

The Studio is a no-code (and low-code) GUI that calls the same library objects
a notebook would: `Recipe`, `Workflow` / `WorkflowSet`, `time_series_cv`,
`iterative_search`, `py_causal`, `py_reconcile`, `py_story`, `py_mlflow.alerts`.
It does **not** reimplement models. If a catalog entry is missing from the
library, the executor will fail rather than invent a result.

```bash title="Local Hub: backend :8000, frontend :5173"
# Backend — FastAPI, port 8000, routes under /api
cd react-dashboard/backend && uvicorn main:app --reload --port 8000

# Frontend — Vite, port 5173 (proxies /api → :8000)
cd react-dashboard/frontend && npm run dev
# Open http://localhost:5173/  → Spatial Hub Mission Overview (default)
# Classic sidebar is opt-in: /classic or /workflow/data
```

**First session:** Mission Overview → **Start with data** (Data station) →
**Build a workflow** → **Run workflow** on Overview (or Execute in Build).
When the Hub Build config is valid, Overview's **Run workflow** CTA executes
immediately (`useRunExecution` / `POST /api/workflow/run`); incomplete config
steers to Build. Result stations (Models, Forecast, Backtest, Explain, …)
stay dimmed until a run finishes. Hub does not redirect
to `/dashboard/*`. **⌘K** jumps stations; **← Classic** is the opt-in sidebar.

![First Hub session: Data → Build → Run workflow (or Build Execute) → Models / Forecast un-dim. Both CTAs POST /api/workflow/run.](../images/quickstart/qs_first_session.png)

There is no `/api/v1` prefix. `API_PREFIX` is `/api`. The workflow execute
path is `POST /api/workflow/run` (the frontend helper is
`apiClient.ts` → `/workflow/run`).

## Architecture (do not cargo-cult older docs)

| Piece | Reality |
|-------|---------|
| State | Zustand: `workflowStore.ts`, `resultsStore.ts`, `navigationStore.ts` |
| Data fetching | Hand-rolled `fetch` wrapper (`src/api/`). **No** `@tanstack/react-query` |
| Persistence | Workflow config in `localStorage` |
| Code split | Heavy tabs via `React.lazy()` |
| Theme | CSS variables on `<html data-theme>`, emerald palette |
| Dev proxy | Vite `server.proxy` forwards `/api` → `http://localhost:8000` |
| Split deploys | `VITE_API_URL=https://backend.example.com/api` |

![Auth follows the bind: 127.0.0.1 stays open; a public 0.0.0.0 bind is fail-closed and requires X-API-Key for writes and data/results reads.](../images/quickstart/qs_auth_bind.png)

**Spatial Hub** (`/`) is the long-term default. Seventeen stations in four
bands, from `preview-orbital/sections.ts`: Workflow (Data, Build), Explore
(Explore, Feature Selection, Recipes), Models (Models, Compare, Forecast,
Backtest, Explain), Analyze (Tuning, What-If, Optimise, Reconcile, Reports,
Signals, Experiments). The leaderboard (Pareto front, desirability) is part
of Compare; an old `?section=leaderboard` link opens Compare. Causal Studio
and Monitoring are not stations.

![Spatial Hub station map (teaching diagram, not a product screenshot): 17 stations in Workflow, Explore, Models and Analyze. The leaderboard is inside Compare.](../images/quickstart/qs_hub_stations.png)

Classic sidebar (opt-in only) still groups the same surfaces as three sections
(`navigationStore.ts`):

1. **Workflow** — Data, Build & Execute
2. **Exploration** — Explore (EDA; not a dashboard tab)
3. **Dashboard** — result tabs (see below)

## Workflow builder

Launch this from Hub **Build** (default). `/workflow/build` is the Classic
alias of the same component.

### Data

- Drag-and-drop **CSV** upload. Frequency is auto-detected for Fourier defaults.
- **SQL ingest** (`SqlIngestPanel` → `POST /api/data/ingest-sql`) loads a local
  DuckDB table named `data`. Remote URLs are blocked.
- Choose outcome, date column, optional group column.
- **Create filtered dataset** keeps those roles for columns that remain (groups you unselected and columns you mark Drop are removed). **Save as…** stores a named copy, including the roles, in the dataset library. Auto-detect runs only when the parent dataset has no roles.
- **Expand data preview** opens the table fullscreen. Escape closes it.
- **Date window** trims every group to the latest shared start, or keeps an inclusive start/end range. The banner shows rows and groups before and after. The backend applies that cut before the train/test split. With neither cut set, the run uses every uploaded row.
- **As-of date** keeps, for each observation date and group, the latest vintage dated on or before the chosen date. `select_vintage` is the selection rule. The vintage column is not a predictor. The same date is shown on the header of every tab, stored on the run, and drawn as the forecast origin. Compare warns when the open runs used different dates. A request that omits `as_of` uses every uploaded row.
- **WorkflowSet** on Execute shows per-group prep (default on), pooled fallback (default off), minimum group size (default 30), CV metrics (default off), and parallel workers (default 1). Those values match the library. The advanced hatch keeps the other fitting options.

### Build & Execute

1. **Recipe builder** — searchable step palette from `recipeSteps.ts`.
   Defaults are `all_numeric_predictors` (outcome-excluded). Time-series
   templates set `columns: 'all_numeric'` so lags hit the target in the
   multivariate case too.
2. **Model config** — 77 models in `generatedCatalog.ts` (joined to the
   parameter forms in `modelDefinitions.ts`), including deprecated
   `sarimax_reg`, with 102 model–engine rows. Tunable params are flagged
   for optional CV.
3. **Formula search** has no dashboard panel. The `/api/formula-search/*` and
   `/api/iteration/*` routes are not mounted (the iteration routes were
   removed 2026-07-28). Run `iterative_search` from Python or
   `run_formula_search` from an MCP host (Chapters 22 and 89).
4. **Execute** — `POST /api/workflow/run`. Status polling uses exponential
   backoff (1 s → 5 s max). Nested fits default `per_group_prep=True` and
   skip groups smaller than `min_group_size=30` unless
   `allow_pooled_fallback=True`.

### Feature-selection catalogue

The recipe step library includes **Feature-selection catalogue**. Open it,
filter by step, role, or group, and **Add** a selection step the studio
already knows.

## Dashboard tabs

On Hub these are the Models / Analyze station cards after a run. Classic lists
them under the Dashboard sidebar. Same components either way.

| Tab | Library surface |
|-----|-----------------|
| **Model Details** | `extract_outputs()` — coefficients, residuals, fitted vs actual; sign-violation alert on the coefficient table |
| **Model Comparison** | Side-by-side metrics and the Model Leaderboard (ranked test metrics, Pareto front, desirability; on a grouped run the rank, the front and the desirability bounds are computed within each group); **Stacking** sub-tab → `/api/stacks/ensemble` (a nested run blends per group, ranking members on the earlier half of each group's test rows and scoring on the later half; standard and global runs blend with a meta-learner fitted on out-of-fold predictions, taken from expanding windows of time when the run has a time-series model such as `arima_reg`). `/dashboard/leaderboard` opens this tab. Backtest is its own station, not a Comparison sub-tab |
| **Backtest** | `VintageCV` on the Backtest station (`features/backtest/BacktestTab`). With an as-of date set on the Data tab, the folds read every vintage published by that date, and each fold trains on what was published by its own forecast date. A finished run shows a Drift Summary (`DriftPanel`, `GET /api/backtest/drift-analysis/{id}`) |
| **Explain** | SHAP, Relationships (PDP / ICE / ALE), and the Story panel for the selected model (`features/explain/ExplainTab`) |
| **Tuning** | `tune_grid` / `tune_random` / `tune_bayes` / racing / `tune_sim_anneal` / `tune_genetic` via `WorkflowSet.tune_*` |
| **Forecast** | Horizon (integer or a phrase such as `1 year`) and optional `conf_interval` / `conf_method` through `/api/forecast/*` (needs a live `jobId`) |
| **What-If** | Scenario / sensitivity overlays (`/api/whatif`); **Fold stability** |
| **Optimise** | Search predictor values on a fitted model without refitting (`/api/optimize`, `features/dashboard/OptimiseTab`). The panel moved here from What-If |
| **Experiments** | Run history from the dashboard's stored results (`/api/experiments`). Reopen loads a past run and opens Model Comparison |
| **Reconcile** | `NestedWorkflowFit.reconcile(hierarchy, method=MinTrace("ols")\|BottomUp()\|…)` — not a `"mint_shrink"` string |
| **Reports** | `py_story` (`ModelStory`) plus **Governance** (`GovernancePanel`) |
| **Causal Studio** | Not available: no `/api/causal` route is mounted in `main.py`. Use `py_causal` (`balance_check`, `overlap_check`, `estimate_cate`) from Python or MCP |
| **Monitoring** | Not available: no monitoring route is mounted in `main.py`. Use `build_monitoring_snapshot` / `deliver_alerts` from Python |

Exploration is a **section**, not a fourth dashboard tab. It includes
log-scale / facet-by-group Plotly controls and **Server EDA**
(`ServerEDAPanel`). `main.py` mounts `/api/diagnostics` for influence,
yardstick curves, and tree rules (`/capabilities`, `/influence`, `/curves`,
`/rules`). ACF/PACF, lag-coverage and `profile_panel` stay library/MCP
helpers; those four routes do not serve them.

### Coefficient sign warnings

On **Model Details**, linear coefficients are checked against signs declared
before the fit. When a coefficient breaks that sign, an alert names the
variables: the expected sign was violated, and the fitted coefficient points
the other way.

### Forecast arguments

**Horizon (steps)** accepts an integer from 1 to 365, or a phrase such as
`6 months`, `1 year`, or `2 weeks`. A phrase is counted from the training
dates. A daily series whose window includes 29 February is 366 steps, and
the control previews that count. The integer cap of 365 does not apply to a
phrase. **Interval coverage** is optional: 80%, 90%, or 95% is sent as
`conf_interval`. None omits coverage. When a coverage is set, **Interval
method** can stay on Auto (conformal, then the model's own interval) or
select `conformal_split` or `conformal_default`. **Advanced** holds
`keep_data` and `arrange_index`, both off unless checked.

### What-If fold stability

**Fold stability** runs `importance_over_resamples` on held-out resample
windows of the stored training rows. The panel shows the summary — variable,
mean, SD, and mean rank — under “Importance stability across held-out
windows”.

### Compare profiler

The side-by-side prediction profiler is on Compare
(`CompareProfiler` in `ModelComparisonTabNew.tsx`). One shared slider and one
What-If curve per selected model; the numbers are the arrays from
`POST /api/whatif/profiler`. It shipped in
[PR #264](https://github.com/m-deane/py-tidymodels2/pull/264) (merged 2026-10-18).

## Dashboard screenshots

These are real captures of the dashboard running locally (backend on :8000, Vite dev server on :5173) on 2026-12-04, dark theme, taken through the same `POST /api/workflow/run` route the Build page calls (seed 42, first 80/20 time split). The run set and the capture steps are listed in `.claude_plans/textbook-ledger/screenshot-catalog.md`. Data is the bundled `refinery_margins` example (global and nested runs, a tuned run), `airpassengers` (time-series run) and `preem` (`dynamic_reg`). The Backtest and Reconcile tabs have no capture: Backtest needs an as-of (vintage) column that no bundled example has, and the Reconcile result panel did not render in the capture session, so I have not drawn either.

### Data and exploration

![Data tab with nothing loaded: upload drop zone and the Dataset library of bundled examples.](../images/dash/dash_data_upload_examples.png)

![Column Role Assignment after loading refinery_margins: target, date, group (10 countries) and the per-column role table.](../images/dash/dash_data_refinery_loaded.png)

![Data Exploration: value-over-date line chart with one line per country.](../images/dash/dash_explore_column_stats.png)

![Data Exploration: Pearson correlation matrix for one group (Rows = Algeria, 1 of 10 groups).](../images/dash/dash_explore_correlation.png)

### Recipes and feature selection

![Recipes page with no steps: the recipe builder, generated Recipe code and the recipe grid builder.](../images/dash/dash_recipes_empty.png)

![Recipes page after quick-adding Lag then Rolling: two-step pipeline with the step Inspector open.](../images/dash/dash_recipes_lag_rolling.png)

![Feature Selection results for five methods: status per method, kept and dropped counts, and the Apply 13 columns control.](../images/dash/dash_featsel_results.png)

![Feature Selection consensus: methods keeping each column and the Column / Votes / Kept-by table.](../images/dash/dash_featsel_consensus.png)

### Build and results

![Build & Execute overview: dataset, recipe, model, split and cross-validation summary and the Start Workflow bar.](../images/dash/dash_build_overview.png)

![Model Details, Forecast vs Actuals: performance metric tiles, residual diagnostics and the train/test split line.](../images/dash/dash_details_forecast_vs_actuals.png)

![Model Details, Residuals: four-panel residual plot (vs fitted, over time, histogram, normal Q-Q).](../images/dash/dash_details_residuals.png)

![Model Comparison, Model Leaderboard ranked on Test RMSE per group and overall.](../images/dash/dash_comparison_model_leaderboard.png)

![Explain, SHAP Summary: mean absolute SHAP importance per feature (country dummies appear as separate bars).](../images/dash/dash_explain_shap_summary.png)

![Tuning: selected configuration (trees 200, min_n 2) with the Best and 1-SE configuration cards.](../images/dash/dash_tuning_overview.png)

![Forecast: 12-month arima_reg forecast after the airline series, with the values table and CSV / Copy controls.](../images/dash/dash_forecast_airpassengers_ets.png)

### What-If, Optimise, Reports and Experiments

![What-If at baseline: feature sliders with number boxes; the prediction equals the baseline.](../images/dash/dash_whatif_baseline.png)

![What-If after typing a new value into one input: the prediction differs from the baseline and the page shows 1 changed.](../images/dash/dash_whatif_changed.png)

![Optimise result: per-predictor baseline, best and change table with the extrapolation and bounds warnings.](../images/dash/dash_optimise_result.png)

![Reports, Executive Summary template: template gallery and the first tiles.](../images/dash/dash_reports_executive_summary.png)

![Experiments: run history with Reopen and Load settings.](../images/dash/dash_experiments_history.png)

One limitation seen in the same session: the Forecast panel for the `dynamic_reg` run (preem) answered "No real forecast available" because the PyMC workflow could not be pickled on this install; Model Details for that run does work (`dash_details_dynamic_reg_coefficients.png`). I did not test it further.

## Library ↔ Studio parity (ultra-review, 2026-09-06)

Verified against `Recipe.step_*`, `MODEL_FACTORIES`, `modelDefinitions.ts`,
and `main.py` routers.

### Present and wired

| Library | Studio |
|---------|--------|
| 77 catalog models / 102 model–engine rows | `generatedCatalog.ts`, joined to `modelDefinitions.ts` and `MODEL_FACTORIES` (optional extras: neural prophet, pymc, econml, meta-learners) |
| 184 `Recipe.step_*` methods | Catalog (`CATALOG_STEPS`, 184) + executor / bake-preview. `step_temporal_resample` and `step_select_consensus_boruta(n_runs=)` are included |
| `iterative_search` | No dashboard panel. Library and MCP (`run_formula_search`) only |
| `py_causal` diagnostics | No mounted route; library and MCP only |
| `build_monitoring_snapshot` | No mounted route; library only |
| `profile_panel` / ACF / PACF / `plot_lag_coverage` | Library/MCP helpers; no mounted diagnostics route |
| `step_temporal_resample` | Recipe palette + bake preview |
| Hierarchical reconcile | Reconcile tab |
| Vintage backtests | Backtest station |

### Intentional catalog aliases (not missing methods)

The frontend lists convenience names the executor maps onto real methods.
The library has both `Recipe.step_corr` (unsupervised) and `Recipe.step_select_corr`
(supervised). The dashboard executor still maps the palette name
`step_corr` → `step_select_corr`. `step_macd` / `step_rsi` / `step_sma` / …
→ the financial family. `step_eix` is **rejected** in the executor: it needs
a pre-fitted XGBoost/LightGBM model, which the GUI cannot supply.

### Library-only (no Studio UI yet)

Use a notebook, script, or MCP — do not expect a button:

- `WorkflowSet.fit_backtests_grouped` (panel vintage rebuild; the series column is `group_col=`)
- `WorkflowSet.from_variants` / `DatasetVariant`
- `detect_anomalies`, `predict_nowcast`, `intermittent_recipe`,
  `compose_direct_multi_horizon_forecast`
- `final_revision_metrics`
- Scheduled residual checks: none ship with the library; schedule your own
  job (Chapter 89, Layer 4). There is no Monitoring station.
- Raw-path `ModelFit.update()` — **not** implemented for TS engines;
  do not fake it in the Studio

## API map

All of these are mounted in `react-dashboard/backend/main.py` under `/api`:

`/data`, `/recipes`, `/models`, `/workflow`, `/results`, `/export`,
`/interpret`, `/conformal`, `/stacks`, `/backtest`, `/story`, `/forecast`,
`/formula`, `/reconcile`, `/metrics`, `/whatif`, `/optimize`, `/diagnostics`, `/signals`
(Python 3.10+), `/automl`, `/residuals`, `/mlflow`, `/templates`,
`/feature-selection`, `/experiments`, plus the wizard routes at the bare `/api` prefix.

## HuggingFace deploy

The Space serves a **prebuilt** `frontend/dist/`. The Dockerfile does not
run `npm run build`. Official path (not `git push` to HF):

```bash title="HF deploy: prebuild frontend, then prune"
cd react-dashboard/frontend && npm run build && cd -
python react-dashboard/deploy/deploy_to_hf.py --dry-run
python react-dashboard/deploy/deploy_to_hf.py --prune
```

Requires `hf auth login` or `HF_TOKEN`. See `react-dashboard/deploy/README.md`.

## See also

- Root operator walkthrough [REACT_DASHBOARD_GUIDE.md](https://github.com/m-deane/py-tidymodels2/blob/main/quickstart/REACT_DASHBOARD_GUIDE.md) (Spatial Hub first session)
- Textbook [Chapter 82](../chapters/30-interactive-visualizations-and-dashboards.md) §30.12 catalog and **§30.13 first-session walkthrough**
- [Chapter 88 — Approval gates: what exists](../chapters/42-approve-gated-operator-sessions.md)
- [Chapter 68 — Feature selection playbook](../chapters/47-feature-selection-playbook.md)
- [Chapter 89 — Agentic workflows](../chapters/48-agentic-workflows.md)
- [Chapter 22 — Iterative Search](../chapters/14-iterative-search.md)
- [Chapter 67 — Causal Inference](../chapters/26-causal-inference.md)
- [ITERATIVE_WORKFLOW_SEARCH.md](./ITERATIVE_WORKFLOW_SEARCH.md)
- Root `CLAUDE.md` — React Dashboard Architecture
