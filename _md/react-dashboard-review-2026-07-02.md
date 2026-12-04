# React Dashboard Review — Functionality, Parity, E2E & UX Audit

**Date:** 2026-07-02
**Method:** Bayesian multi-agent review — explicit priors from CLAUDE.md (treated as hypotheses at ~0.8 confidence, not facts), three independent evidence layers (static code inventories by parallel agents, runtime probes executing the actual code, full-browser Playwright E2E against the live app), adversarial spot-verification of the highest-severity claims. Every finding below carries a posterior confidence and the evidence that set it.
**Scope:** `react-dashboard/` (FastAPI backend + React/Vite frontend) vs the py-tidymodels core library at v1.0.2.

---

## Executive summary

The dashboard is architecturally in good shape — the three model registries (backend `models.py`, executor `MODEL_FACTORIES`, frontend `modelDefinitions.ts`) are **in sync at 56 models**, the executor can reach effectively **all 164 recipe steps** via its generic dispatch fallback, all 7 tuning methods are wired, model-param coercion (`exp_smoothing 'none'→None`, `tree_depth`, `sarimax→arima`) is correct, and error surfacing in the UI is genuinely good. The visual design (Spatial Hub, emerald theme) is polished and the "never fabricated, marked pending" honesty rule in the leaderboard is a great pattern.

But the run-payload contract between the three layers has drifted in ways that **silently corrupt or crash real user runs**:

1. **Any run containing the curated "Rolling Statistics" step fails** (catalog default params crash `prep()`).
2. **Explicit per-step column picks are silently discarded at run time** (while the bake *preview* honors them — the user sees one recipe and fits another).
3. **The NaN-handling config the UI collects never reaches the executor** (stripped by Pydantic).
4. Several validated-but-ignored fields (`cv.slices`, `metrics.primary`, CV opt-in flags) make the UI lie about what the run will do.

All four are cheap to fix (single-file, few-line changes in `workflow_executor.py` / `workflow.py` Pydantic models).

---

## 1. Broken functionality (confirmed, ordered by severity)

### C1 — `step_rolling` catalog default crashes every run containing it
**Confidence 0.99 (confirmed at unit, API and browser level).**
Frontend sends `stats` as a comma-joined string (`"mean"` — `recipeSteps.ts:1009`, `mapEngineStepConfig.ts:79-82`). The executor's `step_rolling` branch (`workflow_executor.py:2147-2153`) forwards it **unparsed**, unlike the adjacent `step_lag`/`step_ewm`/`step_expanding` branches which all CSV-parse. `StepRolling.prep` then iterates the string char-by-char.
**E2E repro:** upload CSV → add "Rolling Statistics" from the Time Series catalog (defaults untouched) → Start Workflow → run fails: `Unsupported rolling stat(s): ['m', 'e', 'a', 'n']`. The UI surfaces the error (good), but the curated step is unusable.
**Fix:** apply the same string→list parse used at `workflow_executor.py:2119-2127`.

### C2 — Explicit column selections silently ignored at run time; preview and run diverge
**Confidence 0.99 (runtime + E2E coefficient evidence).**
User-picked columns serialize as `{columns: [...]}` (`serializeStepColumns.ts:24-27`, locked by its test). Executor `_parse_columns` (`workflow_executor.py:1700-1727`) has branches for `all_of`/`selector`/`pattern_combo`/list/str but **no `columns` branch** → returns `None` → the step falls back to its default selector. The `/recipes/bake` preview endpoint **does** handle `columns` (`recipes.py:2035-2037`), so the preview shows the recipe the user configured while the run fits a different one.
**E2E evidence:** configured `step_lag` on `price_index` only; the fitted model's coefficients include `promo_intensity_lag_1/lag_4`.
**Fix:** add a `columns` branch to `_parse_columns` (mirror `_parse_bake_columns`).

### C3 — `nan_handling` config is collected by the UI and silently dropped
**Confidence 0.95 (runtime-confirmed via `WorkflowConfig(**cfg).model_dump()`).**
Frontend sends `nan_handling {enabled, strategy, target_column, date_column}` (`workflowExecutionService.ts:190-197`); `WorkflowConfig` (`workflow.py:98-211`) declares no such field and no `extra='allow'`, so Pydantic strips it; `_apply_nan_handling` (`workflow_executor.py:1176-1241`) always no-ops. Users choosing truncate/drop strategies get only the unconditional NaN-target safety net.
**Fix:** declare a `NaNHandlingConfig` field on `WorkflowConfig`.

### C4 — Leaderboard/stats: no test-split rows server-side; visible duplicate-model artifact
**Confidence 0.9 (API + browser evidence).**
The stats table for a standard run contains only `split='train'` metric rows (34 train rows, 0 test) even though outputs contain proper test rows. Backend `GET /results/{job}/leaderboard` therefore returns `test_rmse: null, rank: null` for every model. The frontend leaderboard *mitigates* by recomputing test metrics client-side from outputs (`resultsStore.ts:452-468`) — but the mitigation exposes an artifact: **a single-model run renders as "2 models"**, the same `recipe_1_linear_reg` listed twice (group `-` and group `global`) with conflicting metrics (Test RMSE 7.00 vs 7.45, R² 0.98 vs 1.00). This directly undermines the leaderboard's "never fabricated" trust promise, and anything reading the server-side stats/leaderboard (exports, API consumers) sees train-only or null test metrics.
**Fix:** emit test-split stats rows from the executor's evaluate pass; dedupe the store's model aggregation (group `-`/`global` unification).

### C5 — Frontend offers CV methods the backend cannot run
**Confidence 0.95 (API-confirmed).**
`cvDefinitions.ts` catalogs `loo_cv`, `mc_cv`, `bootstrap`; the executor supports only `time_series_cv, sliding_window, vfold_cv, group_vfold_cv, nested_cv, global_cv, initial_time_split` (`_create_cv_splits`). Selecting the unsupported three fails the run at 30% with `Unknown CV type` (error is surfaced, but the picker should not offer them).

### C6 — `cv.slices` validated but never forwarded
**Confidence 0.9.** `CVConfig` validates `slices` and `/workflow/estimate` uses it for fold counts, but `_create_cv_splits` (`workflow_executor.py:3751-3816`) never passes `slice_limit=` to `time_series_cv` (defaults unlimited). The runtime estimate diverges from what actually runs.

### C7 — `metrics.primary` ignored by the executor
**Confidence 0.9.** Tuned-model finalization (`:5615-5617`), `rank_results` (`:5818`) and CV collection (`:5962`) all use `metrics.all[0]`; a user setting primary=`mae` with `all=['rmse','mae']` silently gets rmse-optimized selection. Only `GET /results/{job}/leaderboard?primary_metric=` honors it.

### C8 — CV-metrics opt-in unreachable over the wire (doc drift)
**Confidence 0.9.** Executor honors `cv.enabled`/`cv.include_cv_metrics` (`:238-273`) but `CVConfig` declares neither (runtime `model_dump()` keys: `[assess, cumulative, initial, skip, slices, type, v]`), and the frontend never sends them nor offers `fit_resamples`. From the dashboard, CV metrics run **only** when tunable params exist — CLAUDE.md's `cv.enabled=True` opt-in path is dead over HTTP.

### C9 — WebSocket message-shape drift (3 issues) + dead WS-gated polling
**Confidence 0.85.** (a) Backend `workflow_start` sends `{type,total}` only; frontend reads `data.workflow/index/total` → NaN progress on that tick (`workflow.py:898-901` vs `apiClient.ts:559-561`). (b) Backend never emits `workflow_complete`; that frontend case is dead. (c) Backend emits `cancelled` on DELETE /cancel; frontend switch has no `cancelled` case — cancellation surfaces only via polling. Additionally `onConnectionChange` is never invoked by `apiClient.monitorWorkflowProgress`, so `wsConnected` stays false and the "poll only when WS disconnected" gating always polls at disconnected cadence.

### C10 — Backend fresh-install breakage
**Confidence 1.0 (hit during this review).** `backend/config.py` imports `pydantic_settings`, which is missing from `requirements.txt`; `uvicorn main:app` crashes on a clean environment. Also `-e ../../` in `requirements.txt` only resolves when pip runs from `backend/` (breaks `pip install -r react-dashboard/backend/requirements.txt` from repo root).

### C11 — Uploaded dataset does not survive a page reload
**Confidence 0.85 (observed repeatedly in fresh browser contexts).** After F5, the Build section shows "No data loaded" and the formula resets to `outcome ~ .` even though the workflow store is persisted — the dataset/roles slice isn't rehydrated (or is keyed to a session that's gone). Users lose their upload + role config on refresh.

### Latent (dead code, no current user impact)
- `apiClient.getColumns` calls `/data/columns/{id}`; the real route is `/data/{file_id}/columns` — zero callers today (`apiClient.ts:524` vs `data.py:391`).
- `api/workflowApi.ts` is an unused duplicate API client with a drifted `split_config {train_prop}` shape that matches neither executor key.
- `TuningExplorer.tsx:21,175` claims the tune-landscape endpoint "does not exist", but backend defines `GET /results/{job_id}/tune_landscape` (`results.py:1746`) — stale comment, feature never wired.

### Checked and NOT broken (refuted / verified MATCH)
- Core run payload contract (roles, split, recipes, models, workflow_set, tuning knobs for all 7 methods, conformal flags) — **MATCH** field-by-field.
- Model param coercion incl. `exp_smoothing 'none'→None`, `decision_tree tree_depth`, quantiles CSV→floats, gam_boost/stl_boost/theta/naive_bayes remaps — **MATCH** (`coerce_model_params`, `workflow_executor.py:829-968`).
- `per_group_prep=True` default — confirmed on all three layers (store `:421`, Pydantic `:194`, executor `:4496`).
- Status polling: linear 1s→5s ramp over 10 polls, *deliberately* not exponential (comment in `pollingBackoff.ts:27`) — CLAUDE.md's "exponential backoff" is doc drift only.
- Fourier period auto-detection is frontend-side by design; executor falls back to 365.
- Happy-path E2E (upload → roles → lag step → linear_reg → run → results → leaderboard) **works end-to-end**, with clear completion state and real metrics.

---

## 2. Missing functionality vs the core library (parity gaps)

| Capability (library) | Backend | Frontend | Wired E2E | Impact |
|---|---|---|---|---|
| h-step future forecast (`WorkflowFit.forecast`) | `/api/forecast/*` exists | `ForecastPanel.tsx` exists but is **never mounted** | **No** | **High** — a forecasting dashboard without a reachable future-forecast UI |
| Stacking/ensembling (`py_stacks`) | all 6 `/api/stacks` routes | `StackingPanel` orphaned (removed from `ModelComparisonTabNew.tsx:93-96`) | **No** | High |
| `fit_resamples` (CV-only evaluation) | executor supports it | not in the tuning-method picker | No | Medium-high |
| Desirability scoring (`WorkflowSetResults.desirability`) | — | — | No | Medium — natural leaderboard extension |
| Pareto front (`WorkflowSetResults.pareto`) | — | — | No | Medium |
| Residual boosting (`fit_residuals`) | — | — | No | Medium |
| What-if sensitivity (`POST /whatif/sensitivity`) | exists | `whatIfSensitivity` exported but never called (`api/whatif.ts:104`) | No | Medium |
| What-if per-group (`group_val` on POST predict/sensitivity) | supported | FE request types omit it → nested fits always use default group | Partial | Medium |
| py_sensitivity's 10 methods (pfi/pdp/ice/ale/oat/tornado/elasticity/morris…) | — | only SHAP/PDP via interpret + whatif | Partial | Medium |
| `IterationState` multi-round search | — | — | No | Low-medium |
| `time_series_cv` slice control | validated only | sent | **No (C6)** | Medium |

**Backend-only orphan surface (no frontend caller — prune or wire):** all 5 `/api/metrics/*`; workflow persistence (`save/list/get/update/delete`, `/workflow/metrics`); the models catalog GETs + `/models/validate` (frontend uses local `modelDefinitions.ts`); recipes catalog (`/steps`, `/validate`, `/categories`); `/data/list|analyze|roles|sample-datasets|correlations|nan-stats|partial-residuals|forecast-components|quantile_scatter`; `/results/{job}` bare, `/metadata|qq|importance|traffic_lights|tune_landscape|conformal`, `/results/import`; `/story/{id}/key-ranges`; `/automl/status`. Duplicated catalogs (frontend data files vs backend registries) are a standing drift risk — C5 is exactly this class of failure.

**Doc gaps found while verifying priors (CLAUDE.md):** the model table omits the 4 causal meta-learners that exist everywhere (`slearner_reg`, `tlearner_reg`, `xlearner_reg`, `rlearner_reg`); `fit_backtests` lives on `WorkflowSet` (`py_workflowsets/workflowset.py:1083`), not in py_backtest; rsample also exports `initial_split`, `group_vfold_cv`, `training`, `testing`.

---

## 3. UX/UI findings

**Working well:** clear 7-step workflow stepper with live chips; excellent error surfacing (both the rolling-stats crash and the unknown-CV-type error were shown promptly with the real message); "real or marked pending — never fabricated" leaderboard honesty; polished dark theme with 6 theme presets; lazy-loaded sections keep initial load fast; keyboard-shortcuts and command palette (⌘K) present.

**Issues:**
1. **Accessibility — icon buttons with no accessible name.** The Data page alone has ~12 `BUTTON:submit ""` elements (empty name) around the dataset list; screen-reader users get nothing. (Playwright role dump, Data section.)
2. **Pointer-event interception in the recipe builder.** At 1440×900 the "Add <step>" catalog buttons are overlapped by the `recipe-plainspeak` panel / a `space-y-4` container — real mouse clicks are intercepted (Playwright refused the click as unsafe repeatedly; programmatic click required). Likely also affects real users at certain scroll positions.
3. **State loss on reload (C11)** — upload + roles gone after F5.
4. **Leaderboard trust artifact (C4)** — duplicate rows / "2 models" for a 1-model run with conflicting metrics.
5. **Lazy-section loading has no skeleton** — "Loading Build…" spinner replaces the whole pane; a skeleton of the known layout would reduce perceived latency.
6. **No cancel affordance surfaced during runs** — backend supports DELETE /cancel and emits `cancelled`, but the frontend has no handler (C9c) and no visible cancel button in the run progress UI.
7. **CV duration strings** (`initial: "12 months"`) travel as free strings through the payload; no unit validation surfaced in the builder.

**Enhancement shortlist (value × cost):**
1. Mount `ForecastPanel` (route + nav entry) — the library capability is already wired backend-side.
2. Fix C1/C2/C3 (few-line executor/Pydantic patches) and add a contract test that round-trips `convertToAPIConfig` output through `WorkflowConfig.model_dump()` asserting no key loss — would have caught C3, C6, C8.
3. Serve model/recipe/metric catalogs from the backend registries (or generate the TS files from them) to kill the C5 drift class.
4. Add desirability + Pareto columns/toggles to the Leaderboard (library functions exist).
5. Re-mount Stacking behind a flag; wire what-if sensitivity + `group_val`.
6. Surface run cancellation; handle `cancelled` WS message.
7. Rehydrate dataset/roles on reload (persist file_id + roles, refetch columns).
8. Fix a11y names on icon buttons; audit focus order in the builder.

---

## 4. Calibration appendix (priors → posteriors)

**Confirmed priors:** P1 library counts exact (56 model files incl. 1 deprecated; 66 `@register_engine`; 164 `def step_*`; 8 tune methods — verified by grep count). P2 gaps exist (§2). P4 contract drift — strongly confirmed (C1-C9).
**Partially overturned:** P3 — `per_group_prep` and Fourier hold; "CV metrics opt-in via cv.enabled" is true in the executor but unreachable over the API (C8); "exponential backoff" is actually a deliberate linear ramp.
**Overturned doc claims:** CLAUDE.md model table (4 meta-learners missing); `fit_backtests` location.
**Evidence too thin to update (uncovered — needs a follow-up pass):** browser E2E of tuning, grouped/panel fits, what-if/interpret/story/export tabs, conformal flow, bad-CSV upload path, and responsive/contrast audit at 768/1024px. (The review ran during repeated session-limit windows and two container restarts; the static sweep lenses for correctness/UX ran only partially — inventory + contract agents completed fully.) The API-level evidence for these areas (payload contracts verified MATCH) raises confidence they work, but no browser observation exists yet.

**Evidence artifacts:** UI screenshots and the captured real run payload live in the session scratchpad (`e2e_screenshots/`, `ui_run_payload.json`); full agent inventories in the workflow journal (`wfA_result_1..4.json`).
