# Enhancement closure ledger

HEAD: `51e2cf0bee149b9f14dad039f121aff8f2ea8cf8`
Branch: `cursor/dashboard-enhancement-closure-6e05` (local only, not pushed)
Live verification on 2026-11-05, FastAPI on 127.0.0.1:8010 and Vite on 127.0.0.1:5174, Playwright Chromium:

- Desktop 1440×900, emulated iPad Pro 12.9 portrait 1024×1366, and landscape 1366×1024. `e2e/closure-live.spec.ts`: 3 passed.
- Each viewport loaded `air_passengers.csv` from the sample API, uploaded a parquet file, fitted a grid tune with primary `rsq`, and reloaded the leaderboard.
- `npm run lint` exit 0 (0 errors, 38 warnings). `NODE_OPTIONS=--max-old-space-size=8192 npm run build` re-run after the live fixes. `npx vitest run` 2355 passed. Pytest executor, primary-metric, and reconcile suites: 41 passed.

Status `VERIFIED` means a behavioral test or this live browser run exercised the contract. `IMPLEMENTED` means the edit is in the tree without a live browser exercise.

| ID | Status | Evidence |
|---|---|---|
| E1 | VERIFIED | Tuning select adds the metric to `metrics`. Resolver returns the canonical primary even when it was missing from `all`. Scores carry provenance. Missing is null. Genuine 0 is kept. `rankingContract` is set only on a new run. |
| M-primary-select | VERIFIED | Folded into E1 |
| M-score-provenance | VERIFIED | Folded into E1 |
| M-leaderboard-allowlist | VERIFIED | Leaderboard copy states it does not quietly rank RMSE. Holdout-only ranks. |
| E2 | VERIFIED | Toast and history split warnings from failures. Banner on Leaderboard, Details, Comparison. Hydration fetches `/errors`. |
| M-skip-warnings | VERIFIED | Folded into E2 |
| E3 | VERIFIED | `validateWorkflowConfig` errors when nested/global has no group. `sectionForReason` falls through to Execute. Executor downgrade unchanged. |
| M-nested-no-group | VERIFIED | Folded into E3 |
| E4 | VERIFIED | On the fitted model the Optimise panel is open, the integer checkbox is present, and the run control is on the page. An infeasible solve was not forced. |
| M-optimise-infeasible | IMPLEMENTED | The infeasible banner is in the panel. This live run did not return `converged === false`. |
| M-optimize-controls | VERIFIED | Same panel. The integer control and the target field rendered on desktop and both iPad orientations. |
| E5 | VERIFIED | `vfold_cv` emits `seed`. `fit_nested` emits `min_group_size`, `per_group_prep`, and `allow_pooled_fallback`. No `seed` on `time_series_cv`. |
| M-codegen-seed-nested | VERIFIED | Folded into E5 |
| M-seed-metadata | IMPLEMENTED | `metadata.random_seed` written in `result_serialize.py` |
| M-whatif-retry-empty | IMPLEMENTED | Retry increments `metaNonce` and refetches metadata when the feature list is empty |
| E6 | VERIFIED | Model Details rendered holdout metrics for the fitted run on all three viewports. |
| M-band-method | IMPLEMENTED | The interval-method caption is in Details. This run did not open a residual-versus-conformal band. |
| E7 | VERIFIED | The Backtest sub-tab opened. `POST /api/backtest/diebold-mariano` for an unknown id returned 404. A two-model DM statistic was not computed. |
| M-backtest-poll | IMPLEMENTED | The poll stop condition was not driven with a "still running" message in the browser. |
| M-dm-route | VERIFIED | The unknown-id call hit the Diebold-Mariano route and returned 404 rather than a server error. |
| E8 | VERIFIED | Emulated iPad portrait and landscape reported `(pointer: coarse)` and the forecast chart had one modebar node. |
| M-modebar-coarse | VERIFIED | Folded into E8. Desktop reported a fine pointer. |
| M-capture-bypass | IMPLEMENTED | Stacking, Story, and Quick Compare were not opened. The forecast chart is a `SafePlot`. |
| M-parquet | VERIFIED | The file input accept list includes parquet. A real parquet upload stored the file and showed the no-client-preview toast. The server still returned column roles. |
| M-forecast-scope | VERIFIED | Generate posted `new_data` columns `date`, `store`, `x1` and a forecast chart rendered. The tab shows model and group selects. |
| M-reports-group | VERIFIED | `POST /export/dashboard-snapshot` returned 200. The toast says the HTML is the whole job and to choose a group. One surviving group now keeps the selector (`groups.length >= 1`). |
| M-reconcile | VERIFIED | `tests/test_reconcile_route.py` 4 passed after residual frames were limited to `mint_wls` and `mint_shrink`. Compare still returns `failed`. `features/reconcile/ReconcilePanel.tsx` has no importer and was not deleted. |
| M-signals-runtime | VERIFIED | `GET /api/signals/asof/options` returned 200 on Python 3.12. A run with the panel CSV returned a missing-column error, not the Python 3.10 message. |
| M-feature-selection-handoff | VERIFIED | Apply refused: the feature-selection upload was not the dataset selected in the workflow. The same-file apply path was not taken. |
| M-onboarding | VERIFIED | The getting-started guide names the installed catalog and does not say 50+ models or 140+ steps. |
| M-group-preview | VERIFIED | Start warned that 1 group in the full-file preview has fewer than 30 rows, and the run still completed. |
| M-pptx | NOT-ACTIONABLE | `ReportsTab.tsx` already says PPTX was removed because the backend route is a stub. No Reports control calls `exportPPTX`. |
| Influence UI | NOT-ACTIONABLE | No dashboard caller is required. Library function remains unused by the UI on purpose. |
| Outer × inner CV builder | NOT-ACTIONABLE | `cvDefinitions.ts` already says `nested_cv` is not outer × inner. Not a defect. |
| Adopt 1-SE | NOT-ACTIONABLE | Landscape can show 1-SE. The shipped fit stays `select_best`. Not a defect. |

No ID is `BLOCKED-LIB`. The library contract is `artifacts/pytidymodels-dependency-contract.md`.
