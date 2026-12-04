# Dashboard capability review

**Build the metric-selection fix first.** Two separate bugs tell the user a metric was used when it was not. Choosing R², RMSSE, MASE, or an interval score in the tuning panel does not make finalization call `select_best` on that metric. And Details, Comparison, Leaderboard, and Reports can still crown a model whose “Test RMSE” is a train score, a CV mean, or a literal 0. Everything else in this note is behind those two.

Do not deploy from this review. Do not add a new analysis surface to fill a gap the library or an existing pane already covers. The private Space `helwyr55/py-tidymodels-dashboard` was not read. Its revision is **unverified**. Source at `e6cfeda8` is not evidence of what that Space is serving.

## Revisions

| Pin | Value |
|---|---|
| `git rev-parse HEAD` | `e6cfeda8dc88b8bfcab35c4c557a944a4af2cf31` |
| `git log -5 --oneline` | `e6cfeda8` feat(yardstick): add influence_diagnostics (#398); `843abd23` fix(catalog,gdist): regenerate stale catalog with hybrid engines; fix asof 28-8 under strict PIT (#397); `98c75050` fix(py_optimize): close silent failures and false warnings found by Part XI (#396); `5f45ddf6` fix(recipes,workflowsets): knockoff default statistic, grouped backtest predictions, from_cross formula ids (#395); `28bc8d2a` feat(gdist): end-to-end GDIST notebook series (#392) |
| Historical baseline | `544870e6` feat(dashboard): iPad portrait stack and landscape chart bleed (slice 5) (#371). Ancestor only. |
| `git diff --stat 544870e..HEAD -- react-dashboard/` | 209 files, +12129 / −1996. Source drift since that commit. Not a confirmed deploy drift. |
| Space | Unverified. Hub lookup was not retried. |

`react-dashboard/frontend/package.json` scripts: `dev`, `build` (`tsc -b && vite build`), `lint` (`eslint .`), `preview`, `test` (`vitest run`), `test:e2e` (Playwright), `test:e2e:install`. **Lint, build, vitest, pytest, and Playwright were not run.** Tests named below are intended coverage, not a green run.

A later deploy, if one is approved, is `cd react-dashboard/frontend && npm run build`, then `python react-dashboard/deploy/deploy_to_hf.py`. It is not a git push of the monorepo to the Space.

## What is already in place

The app is a six-area studio, not a shell waiting for features.

Routes in `navigationStore.ts` and `routes.ts`: `/workflow/data`, `/workflow/build`, `/exploration`, `/feature-selection`, and `/dashboard/{details,comparison,leaderboard,tuning,forecast,whatif,reconcile,reports,signals}`. `App.tsx` lazy-loads those panes inside section error boundaries and mounts `GettingStartedWizard`.

Upload accepts CSV through the picker, enforces a 100 MB cap, shows parse errors and a dataset-quality panel, and can load sample datasets. Parquet is a backend format (`data.py` allows `.parquet` and `.pq`). The picker copy says CSV only. A parquet drop can still post and then fail to stay selected.

Build & Execute has recipe, model, split, and tuning sections, a client preflight, `POST /api/workflow/validate` then `POST /api/workflow/run`, WebSocket progress with a poll fallback, and cancel. Seed, `minGroupSize` (default 30), and `allowPooledFallback` (default false) are real store fields and executor arguments. Nested skip text is stored on `workflow_errors` with `kind: "warning"`.

The model API lists models, engines, params, availability, validate, and save/load (`models.py`). The executor builds `MODEL_FACTORIES` from that catalog. The tuning panel lists grid, random, Bayes, ANOVA racing, win/loss racing, simulated annealing, genetic search, and fit-resamples. `tune_dispatch.py` calls the matching `WorkflowSet` methods.

Results panes exist and are usable: Details (metrics, coefficients, residuals, SHAP, story), Comparison (weights, calibration when the backend says it is available, backtest and stacking sub-tabs), Leaderboard (group filter, opt-in Pareto and desirability), Tuning landscape (`GET /results/{job}/tune_landscape`, including a 1-SE card), Forecast (live job only, with an empty state for imports), Reports (print, and HTML snapshot for a live job). What-If predict, sensitivity, and Optimise are wired to `/api/whatif` and `/api/optimize`. Reconcile posts to `/api/reconcile`. Signals call `/api/signals` when the API process is Python 3.10 or newer (`main.py` mounts the router only then). Feature Selection is its own section, not a dashboard tab, with a 25-method cap, per-method errors, consensus, CSV export, and recipe-code copy.

iPad rules are in source: 44px targets on coarse pointers, portrait stack and overflow, landscape chart bleed, reduced motion for CSS, Framer Motion, and `SafePlot`, and Plotly `toImage` from Details. Those rules are constraints on anything new. They are not a reason to add another theme.

## Capability matrix

Status is for source at the pin above. “Unverified” means the code path was not executed, or the Space was not read.

| Capability | Status | Where it lives | What is actually wrong, if anything |
|---|---|---|---|
| CSV upload, quality panel, samples, persisted config | Implemented | `DataUploadSection.tsx`, `data.py`, `workflowStore.ts` | Quality warnings do not block Start. |
| Parquet upload | Partial | Backend `data.py`; UI picker is CSV | Drop can upload a file the UI then does not select. |
| Run, poll, cancel, seed | Implemented | `runExecution.ts`, `workflow.py`, `workflowExecutionService.ts` | Cancel is cooperative. Seed is not written into result metadata. |
| Nested fit, min group size, pooled fallback | Implemented at fit time | Store, `ResultChangingDefaults.tsx`, `tune_dispatch.py` 306–357 | UI does not preflight group size. |
| Nested or global with no group column | Partial | Validate warns (`workflow.py` 672–676). Client only `logger.warn`s (`workflowExecutionService.ts` 583–585). Fit falls through to the standard branch (`tune_dispatch.py` 319, 402, 646–647). | Start stays enabled. The run is a pooled model. |
| Skip warnings vs failures | Partial | `kind: "warning"` stored (`tune_dispatch.py` 352–357). `GET /results/{job}/errors` returns it. | Toast and history say “failed” (`runExecution.ts` 401–406, `WorkflowHistoryPanel.tsx` 185–186). The six result panes do not render the list. Reload drops it off the result object. |
| Generated Python vs the run | Partial | `codeGenerator.ts` 1051 emits `vfold_cv` with no `seed`. Nested emit adds `allow_pooled_fallback=True` only when on, and never `min_group_size` (1271–1286). | JSON ledger round-trips those fields. The script does not. |
| Model catalog and tuners | Implemented | `models.py`, `MODEL_FACTORIES`, `TuningConfigPanel.tsx` 49–97, `tune_dispatch.py` | Space extras (which engines import) were not executed. |
| Primary metric vs `select_best` | Partial | The tuning select writes only `primaryMetric` (`TuningConfigPanel.tsx` 1326–1327). The payload sends `metrics.all` from `workflowSetConfig.metrics`, default `['rmse', 'mae', 'rsq', 'smape']` (`workflowStore.ts` 565–566, `workflowExecutionService.ts` 321–324). `_resolve_primary_metric` uses `primary` only when it is already in `all`; otherwise it uses `all[0]` (`workflow_executor.py` 1571–1588). `test_primary_not_in_all_is_ignored` locks that. | RMSSE, MASE, Winkler, and interval coverage never enter the default `all` list, so finalization selects on RMSE. `rsq` is in the list, but the metric set stores the canonical name `r_squared` (`_create_metrics` 2884–2901). `select_best` matches that string exactly (`py_tune/tune.py` 606). A miss raises, and the executor keeps the untuned fit (`workflow_executor.py` 2139–2142). |
| Primary metric vs leaderboard | Partial | Leaderboard allow-list is nine keys and unknown names become `test_rmse` (`results.py` 1561–1571, 1759–1760). UI `LEADERBOARD_METRICS` matches (`leaderboardTypes.ts` 39–49). | Even a correct `select_best` is then re-ranked on RMSE for any metric outside those nine. |
| Holdout score on the decision panes | Partial | `preferServerTestMetric` (`resultsStore.ts` 469–482) | Missing score becomes 0. A real 0 is treated as missing (`if (recomputed)`). Fallback with no split can return a train row as Test. |
| Details, Comparison, Leaderboard, Tuning, Forecast, Reports | Implemented, with the score bug | Tabs in `App.tsx` | Forecast does not pass `modelId` or `group`. Reports HTML snapshot ignores the on-screen group. PPTX is not offered; the backend route is a stub. |
| Prediction bands on Details | Partial | `results.py` can return `method: "residual_based"`. Client type drops `method`. | A constant residual-SD band is drawn as if it were an interval. Comparison calibration is separate and stays hidden unless yardstick records exist. |
| What-If | Implemented | `WhatIfPanel`, `POST /api/whatif/predict` | Metadata-load Retry does not refetch when the feature list is empty. |
| Optimise | Implemented, partial decision | `OptimisePanel.tsx`, `POST /api/optimize`, `optimize_inputs` | Sends bounds and max/min only. Does not read `converged` or `sign_check`. Does not send `expected_signs`, constraints, target, or integer type. An infeasible point is headlined as the prediction. |
| Reconcile | Implemented for bottom-up and OLS | Live panel `components/dashboard/reconcile/ReconcilePanel.tsx` | WLS and shrinkage need residuals. Compare swallows the exception (`reconcile.py` 467–468). A dead panel under `features/reconcile/` posts names this API rejects. |
| Signals | Implemented in source on Python ≥ 3.10 | `SignalsTab.tsx`, `main.py` version gate | On 3.9 the tab is present and the routes are not. Deployed Python was not checked. |
| Feature Selection | Implemented | `/feature-selection`, consensus, CSV and recipe copy | Kept columns are not applied to the open workflow. |
| Vintage backtest | Implemented | `BacktestTab` inside Comparison, `POST /api/backtest/run`, four plots | Any poll error is treated as “still running” (`BacktestTab.tsx` 158–165), then “timed out”. |
| Diebold-Mariano | Mislabelled route, no UI | `backtest.py` `diebold_mariano` calls `test_model_significance` (fold paired t). Library `diebold_mariano_test` is the per-prediction test. MCP tool `compare_models_diebold_mariano` exists. | No frontend caller. |
| Influence diagnostics | Missing UI; library present | `py_yardstick/influence.py` `influence_diagnostics` | No dashboard caller. Not a hole in Details residuals. |
| Outer × inner nested CV | Missing UI; library and MCP present | `cvDefinitions.ts` 206–209 says `nested_cv` is per-group, not outer × inner | Do not add that builder. |
| Coarse pointer, reduced motion, keyboard | Implemented, with capture gaps | `ipad.css`, `index.css`, `SafePlot.tsx`, `useKeyboardShortcuts` | Charts that omit `displayModeBar` keep Plotly’s hover default, so a finger never sees the camera. Four plots bypass `SafePlot` (`StackingPanel`, `StoryTab`, `BacktestTab`, `QuickComparePanel`). |
| Onboarding | Partial | `GettingStartedWizard`, `OnboardingProgress` | Deep link works. Wizard catalog counts are stale. Hub scroll target can miss. Not the first build. |

## Ranked enhancements

Sizes assume one dashboard change set, existing APIs, and no new `py_*` behaviour. S is a caption, type, and a few call sites. M is a store or route change plus the panes that read it. L would be a new modelling procedure. None of these eight is L.

### 1. Use the chosen metric for `select_best`, then stop labelling anything else as Test RMSE

**Build this now.**

**Problem.** The tuning panel’s primary-metric control does not add that metric to `metrics.all`. Finalization therefore keeps RMSE for RMSSE, MASE, Winkler, and interval coverage, and can fail `select_best('rsq')` because the stored name is `r_squared`, leaving the untuned fit. Separately, the number labelled Test RMSE is sometimes the holdout stat, sometimes a train stat, sometimes a CV mean with a null split, and sometimes 0 because nothing was found. Lower-is-better ranking then puts the unscored model first. The same fields feed Comparison weights, the Reports podium, and the history trophy (`runExecution.ts` 365–368 uses `test_rmse || 0`).

**Outcome.** A row shows a score only with a provenance: holdout stat, recomputed holdout, or CV mean. The label says which. Absent scores are blank and unranked. A real zero stays a zero.

**Journey.** After Build & Execute, on Details, Comparison, Leaderboard, and Reports.

**Current support.** Selection: `TuningConfigPanel.tsx` 1326–1327, store default `workflowStore.ts` 565–566, payload `workflowExecutionService.ts` 321–324, resolver `workflow_executor.py` 1571–1588, exact match `py_tune/tune.py` 606, untuned fallback `workflow_executor.py` 2139–2142. `MetricPicker.setPrimary` does add the metric to the list (`MetricPicker.tsx` 66–70). The tuning select does not. Display: `getStatValue` matches every row when split is omitted (`resultsStore.ts` 422–424). `preferServerTestMetric` falls through to that and then `return 0` (469–482). `if (recomputed)` drops a genuine 0. Intended test `aggregateModelStatsNullActuals.test.ts` currently locks a null-split mean into `test_rmse`. Intended test `test_primary_not_in_all_is_ignored` locks the resolver fallback. Neither test was run.

**Surface.** Dashboard only, including `react-dashboard/backend` resolver normalization. No `py_tune` change. Stat rows already have `split` and `mean`.

**Dependencies.** The tuning select must put `primaryMetric` into `metrics` before the run. The resolver must pass the canonical registry name into `select_best`. The display change is the same aggregation the leaderboard already reads.

**Size.** M. Assumption: alias normalization already exists in `normalize_metric_name`, and provenance is a field on the aggregated stat, not a new endpoint.

**Risk.** CV-only jobs would vanish if the leaderboard became test-only. Keep them, labelled CV.

**Acceptance.** A train-only RMSE is not shown as Test RMSE and is not rank 1. No RMSE row means rank null and a blank on Details, not `0.00`. A null-split mean of 150.5 is labelled CV. A recomputed holdout of 0 stays 0.

**Build now.** The fitted hyperparameters and the ranking can both ignore the metric the user chose. A wrong model is worse than a missing chart.

**Do not build now.** The resolver fallback is deliberate when `primary` is absent from `all` (`test_primary_not_in_all_is_ignored`). The display fallback was written so older jobs with no `split='test'` row still render (comment at 462–468). Blanking those jobs without a CV label would look like data loss. People who already use the tuning landscape are looking at trial metrics, not the Test column. The counter-argument does not make a silent RMSE finalization, or a silent 0, safe. Put the chosen metric into `all`, canonicalize the name, and label the score. Do not delete history.

### 2. Show skips and failures where the winner is chosen

**Problem.** A nested run can skip groups under `minGroupSize` and still complete. The completion toast counts those warnings as “workflow(s) failed”. History uses the same caption. Details, Comparison, Leaderboard, Tuning, and Reports never show the list. After refresh, `hydrateFromHistory` does not reload `/errors`, so the result object loses it. The skipped group simply has no leaderboard row.

**Outcome.** Warning-kind rows are warnings. Rows with no `kind` stay failures. The message, which already names the group, is visible on the ranking panes and on the completion toast. Ranked rows stay limited to models that produced stats.

**Journey.** Nested or panel Build & Execute, then Leaderboard and Details.

**Current support.** Capture at `tune_dispatch.py` 340–357 (`wflow_id: "_nested"`, `kind: "warning"`). Route `GET /results/{job_id}/errors`. Client type on `getWorkflowErrors` omits `kind` (`apiClient.ts` 488). Toast at `runExecution.ts` 401–406. History caption at `WorkflowHistoryPanel.tsx` 185–186.

**Surface.** Dashboard only.

**Dependencies.** Hydration must fetch `/errors`, or the banner disappears on reload even though history still has a copy.

**Size.** S. Assumption: one banner fed by the existing array, mounted where `getActiveResult` is read. No new skipped-group schema.

**Risk.** Duplicate text if the same condition is also in `metadata.warnings`. One channel per message. `_nested` is a bucket, so show the message, not only the id.

**Acceptance.** A payload with one real error and one `_nested` warning renders both on the Leaderboard. The warning is not styled as a hard failure. The skipped group is not a ranked row. The same two lines survive a hydration that today omits `/errors`.

**Build now.** The backend already stored the truth. The UI contradicts it on the main path.

**Do not build now.** The warning sentence is already in the history drawer if someone expands the run. A careful reader can see it. Relabelling does not fit the skipped group. That is a reason to keep the copy honest, not a reason to leave “failed” on a skip.

### 3. Do not start a nested or global fit that has no group

**Problem.** Fit mode can say Nested, the grouping control is styled as required, and Start still runs. Validation records a warning. The client logs it and does not toast it. The executor’s nested and global branches both require `has_group`, so the run takes the standard fit else-branch and trains one pooled model.

**Outcome.** Start stays disabled until nested or global has a group column. The existing Fix link scrolls to Execute. Undersized groups already counted on the preview are listed before Start. They do not block the run unless every group would skip and pooled fallback is off.

**Journey.** Build & Execute, panel data.

**Current support.** Warning `workflow.py` 672–676. Log-only client `workflowExecutionService.ts` 583–585. Branch `tune_dispatch.py` 319, 402, else 646. `validateWorkflowConfig` in `runExecution.ts` has no `fitMode` or `groupColumn` check. Group stats are already loaded for the preview.

**Surface.** Dashboard only. Library skip behaviour stays.

**Dependencies.** `sectionForReason` must map the new reason to Execute, not to a generic data error.

**Size.** S for the disable-and-scroll gate. M if the undersized-group list needs a full-file count instead of the preview stats.

**Risk.** Anyone who depended on the silent downgrade must now pick a column or switch fit mode. That is the point.

**Acceptance.** Nested fit, no group column, otherwise valid recipe and model: Start is disabled and the fix control scrolls to `section-execute`. With a group column, `executeWorkflow` is still allowed.

**Build now.** A pooled model sold as nested is a wrong analysis, and the gate is a preflight.

**Do not build now.** The server warning exists, and some workflows may be using the downgrade on purpose. Disabling Start is stricter than a toast. If the preview group list is incomplete, a block based on it would be wrong. Ship the no-column gate first. Keep the undersized list as a warning, not a block, until the count is the full file.

### 4. Treat an infeasible Optimise result as infeasible

**Problem.** Optimise is already on the What-If tab and posts to `/api/optimize`. The panel headlines `predicted` and an improvement. The library sets `converged` false and explains when no feasible point was scored (`py_optimize/optimize.py` 327–350, `NO_SIGNS_WARNING` in `predict.py`). The panel prints warnings in muted type and never reads `converged` or `sign_check`. It also never sends the `expectedSigns` map the builder already stores (`workflowStore.ts` 423), so a run with no signs on the fit always carries the no-signs warning.

**Outcome.** `converged: false` leads with the infeasible warning. The least-violating point stays visible and is labelled as such. `sign_check` rows render. The request includes `expected_signs` from the workflow when the map is non-empty. A checked predictor dropped for bad bounds gets an inline reason.

**Journey.** What-If, after a successful non-time-series fit.

**Current support.** Body in `OptimisePanel.tsx` `runOptimise` (seed 1, `max_evals` 80, objective, bounds). Route catches `ValueError` only (`optimize.py` 88–89). `OptimizeResponse.sign_check` exists on the client and is unused in the result block.

**Surface.** Dashboard only. Do not change `optimize_inputs`.

**Dependencies.** Signs are whatever the fit already has, plus the store map. Time-series fits already 400. Leave that.

**Size.** S without a constraint editor. M if integer type and linear constraints ship in the same change. They should not.

**Risk.** People who treated the least-violating point as the answer lose a false green result. Keep the number. Change the label.

**Acceptance.** A response with `converged: false` and the infeasible warning does not present `predicted` as the decision. A `sign_check` row with `contradicts: true` is visible. A `ValueError` detail is still the panel error string.

**Build now.** The search exists. The failure flag exists. The panel throws the flag away.

**Do not build now.** Many runs are feasible bound searches, and the warning list is already on the card. A banner is easy to overbuild into a constraint studio. iPad portrait cannot take a dense constraint grid (veto below). Pass signs and show `converged`. Leave constraints, target-seeking, and method choice out.

### 5. Make the copied Python script replay the seed and the nested policy

**Problem.** The seed control says it covers splits and CV. The run sends `random_seed`. Copy script emits `vfold_cv(train_data, v=${folds})` with no seed (`codeGenerator.ts` 1051) and `fit_nested` without `min_group_size` or `per_group_prep`. `allow_pooled_fallback` is emitted only when true (1283–1285), so the leak-safe default is invisible. A rerun from the script is not the dashboard run. The JSON ledger already stores the three fields.

**Outcome.** When the script emits `vfold_cv`, it passes the store seed. Nested calls always pass `min_group_size`, `per_group_prep`, and `allow_pooled_fallback`, including false.

**Journey.** Build & Execute, live code preview, after the run is configured.

**Current support.** Seed UI and payload exist. Library `vfold_cv(..., seed=)` exists. Ledger parser already round-trips the fields.

**Surface.** Dashboard only. `codeGenerator.ts`. No library signature change.

**Dependencies.** Ledger tests that snapshot the Python must be updated with the new kwargs.

**Size.** S. Assumption: the emitters are string builders. Do not add `seed=` to `time_series_cv` unless that function accepts it.

**Risk.** Golden script strings change. Emitting `allow_pooled_fallback=False` is noisier and matches the default.

**Acceptance.** `randomSeed` 7, nested fit, `minGroupSize` 10, pooled fallback false: the script contains `seed=7` on `vfold_cv` when that splitter is the one emitted, and `min_group_size=10` plus `allow_pooled_fallback=False` on `fit_nested`.

**Build now.** The script is the reproducibility artifact the UI offers. It currently drops the knobs that change who is skipped.

**Do not build now.** The JSON ledger is the round-trip. Users who copy the script may still edit it. This does not fix the score bug. It is small enough to follow the three decision fixes, not to lead.

## Next three

These are real and smaller. They are not the first pull request.

### 6. Label Details prediction bands with the method already on the response

The interval toggle draws `pred ± z * residual sd` when conformal rows are absent, and the client drops `method`. Caption `residual_based` as one residual standard deviation at every point, not a coverage claim. Caption `conformal` as conformal. Show the 404 detail instead of a conformal-only empty message. S. Dashboard only. Do not remove the band and do not merge this with Forecast’s coverage control. Comparison calibration already stays hidden without yardstick records.

**Do not build now** if the only goal is another chart. The misread is the caption.

### 7. Tell a failed vintage backtest from a slow one, and stop calling the fold t-test Diebold-Mariano

`BacktestTab` catches every `getBacktestResults` error and keeps polling, then says timed out (158–165). A 400 whose detail is the failure string should stop and show that detail. Separately, `POST /api/backtest/diebold-mariano` calls `test_model_significance` (`backtest.py` 1400–1405). The docstring on that method says it is a fold-level paired t-test, not DM. `diebold_mariano_test` is the per-prediction test. No UI calls the route. MCP and the GDIST notebooks already call the real test.

**Build the poll fix.** **Change the route to call `diebold_mariano_test` before any button exists**, so the name matches the statistic. **Do not add the comparison button in the first slice.** A p-value control on a sub-tab is easy to over-read, and the notebooks already cover the test.

### 8. Persist the Plotly modebar on coarse pointers when the caller omitted it

`SafePlot` does not set `displayModeBar`. Plotly’s default is hover, so Model Analysis and Signals figures hide zoom and the camera from a finger. Set `true` only when the caller omitted the flag. Keep an explicit `false`. Keep the coarse removal of lasso, box select, zoom-in, zoom-out, and autoscale. Do not add a backend image route. `POST /api/export/chart` re-renders four chart types. It is not a snapshot of the on-screen div. `ChartDownloadButton` has no callers.

**Do not** put a full modebar on every small multiple. **Do not** remount the unused `MetricSlicersPanel`.

## Specifications for the first three

### Spec A. The chosen metric selects, and the label matches the score

**Scope.** When the tuning primary metric changes, add it to `workflowSetConfig.metrics` before the run is posted. Resolve aliases (`rsq` → `r_squared`, and the registry’s other aliases) before the `primary in all` check, and pass that canonical name to `select_best`. Then change aggregation so `test_*` fields are not a silent mix of holdout, train, CV, and 0. Thread a short label into Details, Leaderboard, Comparison metric headers, and any report tile that prints `test_rmse`. History’s “best model” uses the same value and does not treat missing as 0.

**Files.** `frontend/src/components/workflow/TuningConfigPanel.tsx` (primary `onChange`). `frontend/src/services/workflowExecutionService.ts` (payload). `backend/services/workflow_executor.py` (`_resolve_primary_metric`, `_create_metrics`). `frontend/src/store/resultsStore.ts` (`getStatValue`, `preferServerTestMetric`, `aggregateModelStats`). `frontend/src/features/dashboard/ModelDetailsTab.tsx` (`formatMetric(displayValue || 0)` and the print table). `frontend/src/features/leaderboard/leaderboardTypes.ts` (`buildLeaderboardRows` must not rank a non-finite or non-holdout value as the primary). `frontend/src/features/workflow/builder/runExecution.ts` (history trophy). The comparison and report components that read `modelStats.test_rmse`. `frontend/src/store/__tests__/aggregateModelStatsNullActuals.test.ts`. `frontend/src/components/workflow/__tests__/tuningPrimaryMetricInterval.test.tsx`. `react-dashboard/tests/test_executor_contract_fixes.py`.

**API.** None. Existing stat rows already carry `metric`, `split`, `value`, and sometimes `mean`.

**Edge cases.** Genuine 0. R², where 0 is a real poor score and must not be invented for a missing row. Null-split means that the current test expects to see. Imported results with no server split. Per-group rows. Higher-is-better metrics so a fake 0 does not become the worst model by accident either. Do not fabricate a holdout from train.

**Non-goals.** New metrics. Changing `py_tune.select_best` or yardstick. Hiding CV-only jobs. Reworking Pareto or desirability. Teaching the leaderboard every scaled metric in this change. If the run’s `primaryMetric` is not one of the nine leaderboard keys, the pane should say so rather than quietly ranking RMSE. Extending that allow-list waits until a stored stat row for that metric is confirmed. Selection must still use the canonical name even when the leaderboard cannot yet show it.

**PR sequence.** (1) Put the primary metric into `metrics` and canonicalize it before `select_best`. (2) Provenance in the store and the locked display test. (3) Details and leaderboard labels, nulls unranked. (4) Comparison, reports, the history trophy, and one line when `primaryMetric` is outside the leaderboard allow-list.

**Interaction.** No new hover target. Any new caption is text, not an icon button. Coarse portrait leaderboard already becomes cards. Do not add a wide unwrapped table.

### Spec B. Warning and failure banner on the result

**Scope.** Classify `workflow_errors` by `kind`. Show them on Leaderboard, Details, Comparison, and the completion toast. Fetch them again in `hydrateFromHistory`.

**Files.** `frontend/src/services/apiClient.ts` (type includes optional `kind`). `frontend/src/features/workflow/builder/runExecution.ts` (toast). `frontend/src/components/workflow/WorkflowHistoryPanel.tsx` (caption). `frontend/src/store/resultsStore.ts` (`hydrateFromHistory`). A small banner component used by `ModelLeaderboard.tsx`, `ModelDetailsTab.tsx`, and `ModelComparisonTabNew.tsx`. Backend route stays `GET /results/{job_id}/errors`.

**API.** No new route. Do not fold warnings into a second product if this list is already on the job.

**Edge cases.** Missing `kind` means failure, so old payloads stay failures. `kind === "warning"` is a warning even when `wflow_id` is `_nested`. Empty list renders nothing. Imported results have no job: no banner, same as other server-backed gaps. Do not block Forecast generate on a warning. Do not duplicate a string that is already the toast.

**Non-goals.** Refitting skipped groups. Changing `min_group_size`. Parsing the warning into a structured group table. Showing `metadata.warnings` in this PR unless they are already on the same payload and clearly distinct. The upload temp-id fall-through (`DataUploadSection.tsx` selecting a file after a non-OK upload) is a separate small fix, not this banner.

**PR sequence.** (1) Type and toast and history caption. (2) Banner on Leaderboard and Details. (3) Hydration fetch. (4) Comparison.

**Interaction.** Banner text must wrap. Actions, if any, use `Button` so coarse pointers get 44px. Not a hover-only dismiss.

### Spec C. Group column required before a nested or global start

**Scope.** `validateWorkflowConfig` rejects nested and global when `groupColumn` is empty. `sectionForReason` points that error at Execute. Sticky run bar already disables Start and scrolls. Do not change the executor fallback in the same PR. The standard else-branch remains the safety net if an old client posts the config.

**Files.** `frontend/src/features/workflow/builder/runExecution.ts`. `frontend/src/features/workflow/builder/sectionForReason.ts`. Tests next to the existing run-bar tests (`StickyRunBar`, `sectionForReason`). Optionally toast the server warning in `workflowExecutionService.ts` if validation is bypassed.

**API.** `POST /api/workflow/validate` already returns the warning. This PR does not turn that warning into an HTTP error, so older clients still run. The UI gate is the fix.

**Edge cases.** Fit mode standard with no group still starts. Switching from nested to standard clears the error. A group column that is not in the file stays the existing server error. Preview group counts are not a hard block in this PR.

**Non-goals.** Preflight of every series against `minGroupSize`. Auto-picking a group column. Changing `fit_nested`.

**PR sequence.** (1) Client error and section id. (2) Run-bar acceptance test. (3) Only if needed, surface the server warning string when the client gate is absent.

**Interaction.** The Fix control is an existing button. Do not add a second toolbar cluster on portrait. The grouping `<select>` already needs the 16px coarse font rule. Do not shrink it.

## Interaction vetoes on all of the above

From `ipad.css`, `index.css`, and `SafePlot.tsx`. Fine pointers are not forced to 44px.

- New controls on a coarse pointer are at least 44×44. Header, toast, and portaled controls need `.shell-hit` or `.shell-btn-*`. A `div role="button"` does not inherit the `#main-content button` rule.
- No action whose only affordance is `opacity-0` plus hover.
- Portrait results do not gain another always-visible toolbar. Secondary actions use the existing overflow cluster.
- New wide tables on coarse portrait use card labels or an explicit horizontal scroller. Landscape keeps the table.
- New charts go through `SafePlot`. Default drag on a coarse pointer stays off so the page can scroll. Do not restore lasso or box select.
- A chart the user must save cannot rely on a hover modebar. Use `displayModeBar: true` or one labelled `Plotly.toImage` control.
- `prefers-reduced-motion` already collapses movement. New Framer, GSAP, or Plotly transitions use the same gate. Short opacity fades stay.
- Focused text fields stay at least 16px on coarse pointers.
- No new theme.

## Deferred on purpose

| Idea | Why it waits |
|---|---|
| Feature Selection consensus applied to the builder | Recipe code copy and CSV already leave the page. A handoff can write columns onto a different upload. |
| Influence-diagnostics pane | `influence_diagnostics` landed at this HEAD and has no dashboard caller. Details already shows residuals. |
| Outer × inner nested CV in the builder | The CV list already says `nested_cv` is not that. MCP runs `nested_tune`. A second nested control would be the wrong feature. |
| “Adopt the 1-SE model” | The tuning landscape already shows a 1-SE combo. The shipped fit is `select_best`. The iterative-search note in `CLAUDE.md` says a 48-run check did not favour one-SE on holdout. That is not a ban. It is a reason not to add a refit button in this round. |
| Optimise constraint editor | The API accepts linear constraint dicts. Portrait density and the veto on extra toolbars argue against it until the infeasible banner exists. |
| Forecast model and group picker, horizon CSV | Generate works. The tab ignores `modelId` and `group`, and the backend then takes the first fitted object. Real, and not the ranking bug. |
| Reports HTML honouring the group filter | Print already uses the on-screen group. HTML snapshot is the whole job. |
| MinTrace residual passing | Compare hides the refusal. Show the library error first. Pass residuals only when the column lines up with the hierarchy. Wrong residuals would change the WLS numbers. |
| Parquet in the main picker | Backend already parses it. The dangerous bug is selecting a temp id after a failed upload, and that is smaller than the score fix. |
| Resume an in-flight job after reload | Running state is deliberately not persisted. A restarted API marks leftover jobs failed. |
| Wizard catalog counts and hub scroll | The route still changes. Copy is stale. Not a wrong model. |

## Handoffs for the library

No `py_*` change is required for the three specifications.

- `diebold_mariano_test` and `test_model_significance` stay as they are. The dashboard route is what calls the wrong one.
- `optimize_inputs` already returns `converged`, `warnings`, and `sign_check`.
- `vfold_cv` already takes `seed`. `fit_nested` already takes `min_group_size`, `per_group_prep`, and `allow_pooled_fallback`.
- `influence_diagnostics`, outer × inner `nested_tune`, and `SelectionRule` stay library and MCP features until a later review asks for a dashboard.

## Open questions

- Should CV-only rows stay on the leaderboard under a CV label (recommended) or wait for a holdout?
- Should a labelled residual band remain the Details default when conformal rows are absent?
- Should Optimise’s baseline be the What-If slider row or the training defaults? The parent passes defaults. The panel comment says current baseline.
- Is `features/reconcile/ReconcilePanel.tsx` safe to ignore as dead, given it posts method names the live API rejects?
- Is the Space on Python 3.10 or newer? Signals routes are absent below that.
- Is `ANTHROPIC_API_KEY` present on the Space? `POST /wizard/generate` returns 503 without it. That wizard is separate from Getting Started.

## Evidence

Domain notes, with the citations above re-opened before they were used:

- `.claude/checkpoints/feature-enhancement-review/journeys.md`
- `.claude/checkpoints/feature-enhancement-review/catalog-api-parity.md`
- `.claude/checkpoints/feature-enhancement-review/results-decisions.md`
- `.claude/checkpoints/feature-enhancement-review/advanced.md`
- `.claude/checkpoints/feature-enhancement-review/interaction.md`

This document is the review. It does not change application source. Implementation of Spec A, B, or C needs a separate approval.
