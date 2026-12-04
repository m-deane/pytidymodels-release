# Verification report

Branch `cursor/dashboard-enhancement-closure-6e05` is rebased onto `origin/main` `9d2d18e5`, which contains `283b6ede` (PR #403, catalog regeneration) plus #404 and #405. Those two later commits do not touch this diff. `HF_TOKEN` was not used.

## Live browser run

FastAPI (`/tmp/ptm-venv`, uvicorn) on `127.0.0.1:8010` and Vite on `127.0.0.1:5174` with `VITE_BACKEND_PORT=8010`.

`npx playwright test e2e/closure-live.spec.ts` — **3 passed (1.7m)**.

| Viewport | Pointer | Result |
|---|---|---|
| Chromium desktop 1440×900 | fine (`pointer: coarse` is false) | pass |
| Emulated iPad Pro 12.9 portrait 1024×1366 | coarse | pass |
| Emulated iPad Pro 12.9 landscape 1366×1024 | coarse | pass |

Each run loaded the `air_passengers.csv` sample through `POST /api/data/samples/air_passengers/load` (144 rows), uploaded a parquet file, then fitted `e2e-panel.csv` (40 rows, group `store`, one group under 30 rows). The posted tune was grid, 2 levels, primary `rsq`, and `metrics.all` included `rsq`. The run region said Completed. After reload, the leaderboard kept the model readable and showed “excluded from rankings until you rerun”.

Screenshots and per-viewport JSON: `/opt/cursor/artifacts/browser/e2e/`.

## Local merge-gate results (6 Nov 2026, Europe/London)

GitHub Actions on this repo fails to start because of a billing/spending-limit error. These local commands are the merge evidence.

| Command | Result |
|---|---|
| `npm run lint` in `react-dashboard/frontend` | Exit 0 at 02:56. 0 errors, 38 warnings. |
| `NODE_OPTIONS=--max-old-space-size=8192 npm run build` | Exit 0 at 03:03. Vite built in 2m 58s. |
| `npx vitest run` | Exit 0 at 02:59. 235 files, 2355 tests passed. |
| `pytest react-dashboard/tests -m "not e2e and not performance"` | Exit 0 at 03:29. 1570 passed, 30 skipped, 35 deselected, 33m 27s. |
| `pytest tests/test_architecture/test_generated_catalog.py` | Exit 0 at 02:55. 13 passed in 3.77s. |
| `npx playwright test e2e/closure-live.spec.ts` | Exit 0 at 03:07. 3 passed in 5.2m (desktop 1440×900, iPad Pro 12.9 portrait and landscape). |
| `rg` file-input assertion | Pass. `DataUploadSection.tsx:1197` is `accept=".csv,.parquet,.pq"` on `data-testid="data-upload-input"`. |

## Fixes made while the browser was running

- Dataset library `<details>` was `open={!selectedFile}`, so after the first upload React closed it again on the next render and the sample list could not be opened. It now collapses when a new file id arrives and still follows the summary toggle.
- Reports treated a result as grouped only when `filterOptions.groups.length > 1`. A nested fit that keeps one group now shows the selector (`length >= 1`). An empty list stays hidden. The ungrouped export toast no longer tells you to choose a group that is not on the page.

## Ledger

No row is `OPEN` or `BLOCKED-LIB`.

Live on all three viewports: E1 (posted primary `rsq` plus `rsq` in `all`), E2 fresh rank then reload exclusion, E4/M-optimize-controls (Optimise panel and integer control on the fitted model), E6 (Model Details holdout metrics), E7/M-dm-route (Backtest tab opened; unknown-id Diebold-Mariano POST returned 404), E8/M-modebar-coarse (iPad `pointer: coarse` and one forecast modebar node), M-parquet, M-forecast-scope (chart rendered; posted `new_data` columns `date,store,x1`), M-reports-group (snapshot HTTP 200 and the group-scope toast), M-signals-runtime (`/api/signals/asof/options` 200; schema error, not the Python 3.10 copy), M-feature-selection-handoff (apply refused on a different file id), M-onboarding, M-group-preview (start warned, run completed).

Still implemented, not driven live: M-optimise-infeasible (no `converged === false` result), M-band-method (no residual-vs-conformal caption), M-backtest-poll (no “still running” message), M-capture-bypass (Stacking, Story, and Quick Compare were not opened), M-seed-metadata, M-whatif-retry-empty.

Not actionable: M-pptx, influence UI, outer×inner nested CV builder, adopt 1-SE.

No `py_*` file was edited.

## Deploy still held

Commit, push, and the pull request are the merge step. The Space deploy stays held:

```bash
git add \
  react-dashboard/backend/api/routes/backtest.py \
  react-dashboard/backend/api/routes/export.py \
  react-dashboard/backend/api/routes/reconcile.py \
  react-dashboard/backend/services/executor/result_serialize.py \
  react-dashboard/backend/services/workflow_executor.py \
  react-dashboard/frontend/e2e/closure-live.spec.ts \
  react-dashboard/frontend/src/api/whatif.ts \
  react-dashboard/frontend/src/components/charts/SafePlot.tsx \
  react-dashboard/frontend/src/components/dashboard/QuickComparePanel.tsx \
  react-dashboard/frontend/src/components/dashboard/reconcile/ReconcilePanel.tsx \
  react-dashboard/frontend/src/components/dashboard/whatif/OptimisePanel.tsx \
  react-dashboard/frontend/src/components/ui/GettingStartedWizard.tsx \
  react-dashboard/frontend/src/components/workflow/TuningConfigPanel.tsx \
  react-dashboard/frontend/src/components/workflow/WorkflowHistoryPanel.tsx \
  react-dashboard/frontend/src/components/workflow/__tests__/tuningPrimaryMetricInterval.test.tsx \
  react-dashboard/frontend/src/features/backtest/BacktestTab.tsx \
  react-dashboard/frontend/src/features/dashboard/ForecastTab.tsx \
  react-dashboard/frontend/src/features/dashboard/ModelComparisonTabNew.tsx \
  react-dashboard/frontend/src/features/dashboard/ModelDetailsTab.tsx \
  react-dashboard/frontend/src/features/dashboard/ReportsTab.tsx \
  react-dashboard/frontend/src/features/dashboard/RunIssuesBanner.tsx \
  react-dashboard/frontend/src/features/dashboard/SignalsTab.tsx \
  react-dashboard/frontend/src/features/dashboard/model-comparison/ModelSummaryTable.tsx \
  react-dashboard/frontend/src/features/featureSelection/ExportBar.tsx \
  react-dashboard/frontend/src/features/leaderboard/ModelLeaderboard.tsx \
  react-dashboard/frontend/src/features/leaderboard/__tests__/leaderboardScoringUI.test.tsx \
  react-dashboard/frontend/src/features/leaderboard/__tests__/leaderboardTypes.test.ts \
  react-dashboard/frontend/src/features/leaderboard/leaderboardTypes.ts \
  react-dashboard/frontend/src/features/stacks/StackingPanel.tsx \
  react-dashboard/frontend/src/features/story/StoryTab.tsx \
  react-dashboard/frontend/src/features/workflow/DataUploadSection.tsx \
  react-dashboard/frontend/src/features/workflow/UnifiedWorkflowBuilder.tsx \
  react-dashboard/frontend/src/features/workflow/builder/ExecutionSection.tsx \
  react-dashboard/frontend/src/features/workflow/builder/__tests__/formulaGating.acceptance.test.ts \
  react-dashboard/frontend/src/features/workflow/builder/runExecution.ts \
  react-dashboard/frontend/src/hooks/useWhatIfPrediction.ts \
  react-dashboard/frontend/src/services/apiClient.ts \
  react-dashboard/frontend/src/services/workflowExecutionService.ts \
  react-dashboard/frontend/src/store/__tests__/aggregateModelStatsNullActuals.test.ts \
  react-dashboard/frontend/src/store/__tests__/rankedModelsCache.test.ts \
  react-dashboard/frontend/src/store/__tests__/resultsStoreServerBacked.test.ts \
  react-dashboard/frontend/src/store/resultsStore.ts \
  react-dashboard/frontend/src/store/workflowStore.ts \
  react-dashboard/frontend/src/types/index.ts \
  react-dashboard/frontend/src/types/modelResults.ts \
  react-dashboard/frontend/src/utils/__tests__/codeGenerator.test.ts \
  react-dashboard/frontend/src/utils/codeGenerator.ts \
  react-dashboard/frontend/src/utils/csvExport.ts \
  react-dashboard/tests/test_executor_contract_fixes.py \
  react-dashboard/tests/test_tuning_primary_metric_scaled_interval.py \
  artifacts/enhancement-closure-report.md \
  artifacts/enhancement-closure-ledger.md \
  artifacts/pytidymodels-dependency-contract.md \
  artifacts/feature-enhancement-review.md \
  artifacts/baseline-defects.mjs \
  artifacts/closure-checks.mjs

git commit -m "Close dashboard metric, ranking, and live-verification gaps"

git push -u origin cursor/dashboard-enhancement-closure-6e05
```

Pull request creation and merge are held. The ledger under `.claude/` is gitignored.

```bash
cd react-dashboard/frontend && npm run build
python react-dashboard/deploy/deploy_to_hf.py --dry-run
python react-dashboard/deploy/deploy_to_hf.py --prune
```

Post-deploy health and smoke are held with the deploy.
