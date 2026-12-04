# 09: Integration review of the recent dashboard PRs

Date: 2026-11-07. Baseline: `main` @ `63e0417`.

## Verdict

Of the eight PRs that changed dashboard files since `9d0e3dd`, six are clean. #406 has four confirmed integration defects, one of them high: rankings disappear after a page reload. #428 breaks the frontend lint gate, which now reports 4 errors where it reported 0, and it plots the residual ECDF with a spurious line. Separately, an older route lets one request delete every saved model. No PR introduced that, but it is the most serious item here.

| PR | Subject | Verdict |
|---|---|---|
| #406 | Honour the selected metric and holdout rankings | 4 defects confirmed, 2 plausible |
| #428 | R-package gap ledger, Waves 2-3 (dashboard part) | 1 cosmetic defect confirmed; lint gate red |
| #389 | R-package feature gaps: model registry | Clean |
| #393 | Nested CV label | Clean |
| #395 | Knockoff default statistic | Clean |
| #397 | Catalog regeneration | Clean |
| #403 | Catalog regeneration for `step_corr` and `step_arrange` | Clean |
| #437 | py_optimize design calls (what-if API) | Clean |

#379 to #386 were reviewed when they merged. Their tests still pass on `63e0417`: 94 of 94 frontend tests and 57 of 57 backend tests. The later PRs did not undo them.

## Confirmed findings

Each item below was reported by one reviewer and reproduced by a second agent whose job was to refute it. I reproduced S1 myself.

### S1 (high, older code): one request deletes every saved model

`react-dashboard/backend/api/routes/models.py:3366-3385`. `DELETE /api/models/saved/%2E` gives a `model_id` of `.`. The path is then `SAVED_MODELS_DIR` itself, and the containment check `relative_to` accepts it because a directory is relative to itself. `shutil.rmtree` then removes the whole saved-models directory.

Reproduction: a FastAPI `TestClient` with `SAVED_MODELS_DIR` pointed at a temporary directory holding two models. The response was `200 {"message": "Saved model '.' deleted."}`, and the directory no longer existed afterwards.

This code dates from `444b3cb` (2026-10-26) and is in none of the eight PRs. #380 requires an API key on non-loopback binds, so this needs an authorised caller. A local user or a buggy client is enough.

Fix: reject a `model_id` that is empty, `.`, `..` or contains a separator, and require `model_dir.resolve() != SAVED_MODELS_DIR.resolve()`.

### A1 (high, #406): rankings vanish after a reload

`frontend/src/store/resultsStore.ts:1131`. The result built by `hydrateFromHistory` (around line 1273) has no `rankingContract`. The flag is set only in `services/workflowExecutionService.ts:790`, on the live run, and the backend never sends it. After a reload, `ModelLeaderboard.tsx:281` sets every rank to null. `RunIssuesBanner.tsx:12` then tells the user to rerun.

Reproduction: a scratch Vitest test stubs `fetch`, puts one completed job in history and calls `hydrateFromHistory()`. It reads `rankingContract = undefined`, where `'provenance-v1'` was expected.

The PR's tests set `rankingContract` by hand on a mocked result, so the hydrate path is never exercised.

Fix: have the backend emit the contract in the stored result, or set it in `hydrateFromHistory` once provenance fields are present.

### A2 (medium, #406): MinT `wls` and `shrink` reconciliation always fail

`backend/api/routes/reconcile.py:292-314` (`_aligned_residuals`) and `:388-396`. The residual frame has columns for the bottom series only. `py_reconcile/reconciler.py:124-126` needs residuals for every series in the hierarchy.

Reproduction: a 4-group region/store hierarchy. `mint_ols` succeeds. `mint_wls` and `mint_shrink` raise `ValueError: residuals is missing columns for series: ['Total', 'East', 'West']`, which the route returns as 400. `compare_methods` hides the failure in its `failed` dict.

The residuals are also the first N training rows, where N is the forecast horizon (`iloc[:width]`), rather than the full training residuals. The PR has no test of this route.

Fix: aggregate residuals up the hierarchy with the summing matrix before calling the reconciler, and use all training rows.

### A3 (medium, #406): the what-if Target field does nothing

`frontend/src/components/dashboard/whatif/OptimisePanel.tsx:33,42-45,166`, `backend/api/routes/optimize.py:78`, `py_optimize/search.py:42-51`. The panel shows a Target input and posts it, but it offers only Maximise and Minimise. The library uses `target` only when `objective == 'target'`.

Reproduction: `objective_score(10, 'maximize', 3)` returns 10.0 and `criterion_met('maximize', 10.0, 3.0, True)` returns True, so the target changes nothing and the user gets no warning.

Fix: add a "Hit target" objective that sends `objective='target'`, or hide the field for Maximise and Minimise.

### A4 (medium, #406): "Adjusted R-squared" silently becomes RMSE

`frontend/src/components/workflow/TuningConfigPanel.tsx:1342` offers `rsq_adj`. The metric registry has aliases `adjusted_r_squared` and `adj_rsq` but not `rsq_adj`, so `normalize_metric_name('rsq_adj')` returns None. `workflow_executor.py:1571-1595` then makes `rmse` the primary metric, and `_create_metrics` logs "Unknown metric" and drops the selection. Tuning and ranking run on RMSE, which is the outcome this PR set out to prevent.

Fix: add `rsq_adj` as a registry alias, plus a test that every metric value the panel offers normalises to a registry name.

### B2 (low, #428): the residual ECDF draws a false line

`frontend/src/components/diagnostics/ModelDiagnosticsPanel.tsx`, `CURVE_SPECS.ecdf`. `curves.ecdf_residuals` returns the negative residuals first and then the positive ones, each block starting near zero. A single line trace therefore joins (−max, 1) to the start of the positive block. The data ordering was run; the Plotly render was not.

Fix: sort by residual before plotting, or draw two traces.

### Lint gate (#428)

`npm run lint` on `63e0417` reports 4 errors and 38 warnings. The full Vitest suite passes (2369 tests in 237 files).

All four errors are `react-hooks/set-state-in-effect` in `ModelDiagnosticsPanel.tsx` at lines 253, 350, 413 and 489. Each effect calls `setLoading` and `setError(null)` synchronously before its fetch. At #386 the gate showed 0 errors. Typecheck is clean.

## Plausible, not reproduced

| ID | PR | Location | Claim | Why not confirmed |
|---|---|---|---|---|
| A5 | #406 | `ModelLeaderboard.tsx:79`, `runExecution.ts:387-399` | The leaderboard opens on `test_rmse` whatever primary metric the run chose. | True as read, but the user can switch the metric. The verifier judged this a design gap; the ranking itself is correct. |
| A6 | #406 | `featureSelection/ExportBar.tsx:47-59` | "Apply consensus columns" applies every column that any one method kept. There is no vote threshold. | Read only; the UI handler was not run. |
| C-1 | older code | `backend/api/routes/stacks.py:243` | `/stacks/fit` accepts only stored outputs with a `.pred` column, which standard `extract_outputs` rows lack. | No route call was made, and no UI path feeding it was shown. |
| C-2 | older code | `builder/ModelManager.tsx:538` | Switching engine hides `loss_reduction` and `stop_iter` but still sends them, so they can become tuning axes that do nothing. | Read only. The library ignores them without error. |
| E4 | older code | `stacks.py` around line 385; `models.py:3376` | 500 responses return `str(e)`, and `/models/load` returns `fitted_pkl_path`, which can expose server paths. | No 500 with a path was produced. Exposed binds require an API key. |

## Refuted

| ID | Claim | Why it failed |
|---|---|---|
| B1 | The ensemble builder 404s on nested jobs because the pickle holds only `wf__group` keys. | `tune_dispatch.py:395` also stores the first group under the plain workflow id, so the lookup succeeds. |
| E2 | The feature-selection allowlist is not enforced. | It is only a catalogue badge (`MethodPicker.tsx:175`), and nothing claims to enforce it. Runs are process-isolated. |
| E3 | Two requests can lock the feature-selection endpoint. | The 429 is the intended `BoundedSemaphore(2)` limit. Methods and time per method are both capped. |

## Do the new tests prove their fixes?

Each new or changed test file in #406, #428 and #393 was run on its PR's parent commit in a separate worktree, and again on `63e0417`.

| PR | Fails without the fix | Passes on the parent | Not run |
|---|---|---|---|
| #406 | 9 files: `tuningPrimaryMetricInterval`, `leaderboardScoringUI`, `leaderboardTypes`, `formulaGating.acceptance`, `aggregateModelStatsNullActuals`, `resultsStoreServerBacked`, `codeGenerator`, `test_executor_contract_fixes`, `test_tuning_primary_metric_scaled_interval` | `rankedModelsCache.test.ts` (5 of 5). The change only adds holdout provenance to a fixture, so nothing checks that stats without provenance are excluded. | `e2e/closure-live.spec.ts` needs a live backend |
| #428 | `ModelDiagnosticsPanel`, `EnsembleBuilder`, `ResultsTable`, `test_diagnostics_routes`, `test_feature_selection_route`, `test_predictor_retain_step`, `test_w3_new_models_executor`, `test_whatif` | `test_models_availability.py` (6 of 6). It was retargeted to `rule_fit`/imodels, and no test covers `gen_additive_mod` when pygam is missing. | `test_perf_recipe_grid_scale_2026_06_25.py` needs psutil |
| #393 | `cvDefinitionsLabels.test.ts` (3 of 4 fail on the parent) | none | none |

Every new test passes on `63e0417`.

## What this review did not cover

- Browser tests. `closure-live.spec.ts` and every Playwright spec were not run, and there was no Safari or iPad pass.
- Tests that need psutil or pytest-asyncio. They fail to import in this environment; `test_boost_tree_catboost_params_omit_unsupported` is the known case.
- An end-to-end run of the `RunIssuesBanner` warning path, and of `run_status: completed_with_errors` on runs that only have warnings.
- CPU cost of an unbounded `slice_limit` on `backtest.py:49`, which needs vintage data.
- How the API-key check interacts with each new route.

## Suggested fixes, in order

1. **S1:** guard the saved-model id. This is one function plus a test.
2. **A1:** keep `rankingContract` across reload.
3. **A4:** add the `rsq_adj` alias, plus a test that every metric the panel offers resolves.
4. **A2:** aggregate residuals up the hierarchy for MinT `wls` and `shrink`, plus a route test.
5. **A3:** make the Target field drive the objective, or remove it.
6. **Lint and B2:** restore 0 lint errors in `ModelDiagnosticsPanel.tsx`, and sort the ECDF before plotting.
