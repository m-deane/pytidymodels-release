# global-g0-0: progress

Branch `evo/evo-notes-2026-11-w2/global/global-g0-0`, from `evo/evo-notes-2026-11-w2/base` (7e411cd). Run on 2026-11-15 in a worktree; pages rendered in fallback fonts.

## What changed

**G2: one sample catalogue**
- `backend/sample_data/european_gas_demand.csv` and `commodity_futures.csv` are byte copies of the two `_md/__data` files that were not bundled.
- `GET /api/data/sample-datasets` lists them with role hints. `GET /api/data/samples` and the `SampleDataset` schema are deleted. `POST /api/data/samples/{name}/load` stays.
- The Data tab reads the server listing and shows it once it has answered ("Loading examples" until then). The built-in list in `csvParser.ts` is used only when the request fails or the answer is not a listing.
- A bundled dataset loads with the outcome, date and group its listing declares. Selecting a loaded sample again keeps those roles.

**G4: Data stage**
- The 1240px two-column split is gone; the stage is one column at every width.
- The preview table is `compact` with one-line cells in landscape.
- The Saved Datasets controls stack, so Bulk Delete stays inside the card.
- Review finding, confirmed: with one column the inline preview card and its "Expand data preview" button are below the first screen at 1536x864 (the new e2e test asserts the button's y is past 864). The order was not changed, because where the preview sits is the open G4a decision. A "Preview data" button in the Column Role Assignment header opens the existing full-screen preview from the first screen.

**G5: toasts**
- The dismiss timer depends on the store's stable remover, so a render of the shell no longer restarts it.
- The same message without an action is counted on one card (`xN`) and its time starts over. Messages with an action are never merged.
- Three cards at most; older ones wait behind "N more / Dismiss all".
- Smaller card, width capped to the window, and the classic shell's stack starts below the page title row.

**G1: zoom**
- `ZoomSelect` in the top bar (80, 90, 100, 110, 125%), stored under `ui-zoom`, sets the root font size. Classic shell only.

## Measurements (Chromium, this checkout)

| What | Value |
|---|---|
| Preview table width at 1366 / 1536 / 1920 | 742 / 912 / 1132 px (was 742 / 410 / 520) |
| Preview rows fully shown at 1536, lines in first cell, cell font | 5 of 5, 1 line, 12px |
| Four invalid-file messages, stack height at 1366x768 | 212px (limit 256), 3 cards + "1 more" |
| One toast card | 54px tall; 358px wide at 390, 384px at 1366 and 1440; top at 136px |
| Page title height at 1440, 100% to 80% | 35.7 to 28.6px on all six routes |
| Root font at 80% / 125% | 12.8px / 20px; no horizontal page scroll at 390 at either level |
| Click to Target filled: european_gas_demand / commodity_futures / airpassengers | 343-433 ms / 317-552 ms / 239-258 ms (two runs) |
| Listing request, first / later calls (TestClient) | 0.18 s / 0.03 s |

Screenshots: `/tmp/claude-0/-home-user/c0a5793a-b115-5046-8131-3aa99c036ec5/scratchpad/evo-notes-2026-11-w2/global/` (`toasts-four-*.png`, `toast-one-*.png`, `zoom-80-*.png`, `zoom-125-*.png`, `data-refinery-*.png`).

## Commands and results

- Backend: `python -m pytest tests/acceptance_evo_notes_2026_11_w2/test_global_repo_datasets.py tests/test_sample_catalogue.py tests/test_default_datasets.py tests/test_sample_alias_route.py -q -p no:cacheprovider` gave 31 passed.
- Vitest: the acceptance toast test, `Toast.a11y`, `Toast.stack`, `ZoomSelect`, `Header.asOf`, `exampleDatasets`, and the whole of `src/features/workflow`, `src/components/ui`, `src/components/layout` gave 58 files, 355 tests passed.
- `npx tsc -b`: exit 0. `npx eslint` on the changed files: 0 errors (6 warnings in `DataUploadSection.tsx`, all on lines this work did not touch).
- Playwright acceptance, `e2e/acceptance-evo-notes-2026-11-w2/global/` on ports 8147 / 5247: 8 passed.
- Playwright `e2e/example-dataset-roles.spec.ts`: 5 passed.
- Playwright `ipad-builder`, `ipad-layout`, `ipad-classic-shell`, `filtered-dataset`, `preview-fullscreen`: 37 passed, 1 failed.

## Failures that are not from this work

- `ipad-builder.spec.ts:56` "sample dataset to Start takes at most four taps", portrait 1024x1366 only. The run stops at "Backend server is not available" (the 2 s health check in `apiClient.isBackendAvailable`) before any run request. It fails the same way with the base branch's `src/` and the base selector restored in this worktree; the landscape variant passes with both.
- `closure-live.spec.ts` stops at line 87 because `/tmp/e2e-mini.parquet` does not exist on this machine, before it reaches the selector changed at line 96. That selector change is not exercised by a run here.

## Not done

- The built-in list still carries four entries with no file; it shows only when the listing cannot be read.
- Zoom does not scale Plotly text, the top bar height or px-based spacing, and the Spatial Hub has no control.
- Saved datasets loaded from the server still go through the dtype heuristic (`str` columns are not offered as groups).

## Round 1 fixes (after verification)

- **Sample reselected from Uploaded Files:** the declared roles are now stored on the file entry (`sampleRoles`) when the sample is loaded, and `selectFile` passes them on. Before: `european_gas_demand.csv` came back with target `temperature` and no group, `commodity_futures.csv` with `open` and no group. After: `gas_demand` / `country` and `close` / `commodity`.
- **Column Role Assignment header at 390 and 430:** the header wraps and "Preview data" is an icon button below the `sm` breakpoint. Before: `main` scrollWidth 484 against 390, "All columns" right edge 484 against card edge 373. After: 390 / 390, right edge 341.
- **Top bar breadcrumb at 390:** the trail is hidden when the bar leaves it less than 8rem, and each part shortens with an ellipsis otherwise. Before at 125%: "Workflow" 78.5px wide in a 14.5px slot, cut to "W". The page header below still shows the trail.
- **Feature Selection small labels:** the 10px and 11px labels in `MethodPicker.tsx` and `ResultsTable.tsx` are rem sized. Smallest text is 8 / 10 / 12.5px at 80 / 100 / 125% (was 10px at every level).
- **Tests:** `e2e/example-dataset-roles.spec.ts` (reselect x2, header at 390 and 430, breadcrumb at 100% and 125%) and `e2e/featureSelection-layout-fit.spec.ts` (zoom). The six new tests in the first file fail on 7ac2f0f.

Still open: the Spatial Hub (default shell at `/`) has no zoom control. Its chrome is px sized throughout, so this needs a scope decision, not a local fix.
