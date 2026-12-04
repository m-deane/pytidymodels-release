# evo-notes-2026-11-w2 run ledger

Session base branch: `evo/evo-notes-2026-11-w2/base`, started at 962978d. Integrated head: 3ef54f0 (five cluster branches merged in the order signals, reports, explore, builder, global).

User decisions applied in this run: GQ ignored (personal reminder); W5 keeps the "Expected signs" name inside a new collapsible "Prediction adjustments" group with "?" helper pop-outs; MQ asks for a defect review of the model coefficients panel; F3 removes the Feature Selection row cap and per-method timeout outright. These override the notes' ambiguity and any prior, P7 included.

## §0 Status

| cluster | item | status |
|---|---|---|
| global | G1 | DONE |
| global | G2 | DONE |
| global | G3 | PROPOSED |
| global | G4 | DONE |
| global | G5 | DONE |
| global | GQ | SKIPPED - user decision |
| builder | W1 | DONE |
| builder | W2 | DONE |
| builder | W3 | DONE |
| builder | W4 | DONE |
| builder | W5 | DONE |
| builder | W6 | DONE |
| builder | W7 | DONE |
| builder | W8 | DONE |
| builder | W9 | DONE |
| builder | W10 | DONE |
| builder | W11 | DONE |
| builder | W12 | DONE |
| explore | E1 | DONE |
| explore | E2 | DONE |
| explore | E3 | PROPOSED |
| explore | E4 | DONE |
| explore | E5 | DONE |
| explore | E6 | DONE |
| explore | M3 | DONE |
| reports | R1 | DONE |
| reports | R2 | DONE |
| reports | R3 | DONE |
| signals | S1 | DONE |

Totals: 26 DONE, 2 PROPOSED, 1 SKIPPED.

## §1 Prior update summary

One posterior per prior. A move is bounded by the strongest grade among the contributing cluster rows: STRONG any, MODERATE 0.30, WEAK 0.10.

| P<n> | prior | posterior | grade + evidence | disconfirming |
|---|---|---|---|---|
| P1 (K4, M4, M5, M6, R1, K8 share one root cause: components assume an ungrouped single-model payload) | 0.25 | 0.23 | STRONG (reports, R1 only): on a nested refinery job the tile renderers label rows by model name alone and filter on the first model_id whatever the group (duplicate bar labels, React duplicate-key errors, a 576-point forecast line over 192 dates). The larger half of R1 has a different cause: `ReportTile.tsx` memoised on the filter store's getter functions, which never change. WEAK (signals, side evidence): the three-table Signals flow drops the group column in `signals_service.run_signals` and `SignalsMetricRow` has no group field. | The Reports tab is not ungrouped throughout: `ReportsTab.tsx` shows a group selector, `reportFilterStore.ts` filters by group, the coefficient hooks reacted to the selector, and the HTML export for group=Denmark held no Algeria rows. The as-of panel in the Signals tab handles two plants throughout. K4, M4, M5, M6 and K8 were not examined in this wave. |
| P2 (FC1 is a recipe-generated or outcome-derived column expected in forecast new_data; fix belongs in the backend) | 0.20 | 0.20 | No evidence in this wave; FC1 is in no cluster. | None gathered. |
| P3 (E1, G4, M2, K1, K3 trace to a few shared layout primitives) | 0.35 | 0.29 | STRONG down, twice. G4 (global): the three-column squeeze comes from one container-query rule used only in `DataUploadSection.tsx`, with no Plotly figure on the Data tab. E1 (explore): charts were 208px wide in 1114px and 1504px cards because of `EXPLORE_CHART_CARD`, a fixed grid column defined and used only in `DataExplorationTab.tsx`; Plotly sizing played no part. MODERATE up (signals): the three-table charts were drawn at the server figure's fixed `layout.width` inside 602px and 358px cards, a second instance of the "Plotly without responsive sizing" primitive on a tab P3 does not name. WEAK up (reports): `height="100%"` in a container without height gave 0px charts, local to `ReportTile.tsx`. | E1's mechanism is literally a fixed grid column, and the same rail-and-stage pattern sits in G4's file, so E1 and G4 may share a layout family. Half of G4's symptom comes from the shared `components/ui/DataTable.tsx` default (14px wrapping cells), used the same way in `DataExplorationTab.tsx`. M2, K1 and K3 were not examined. |
| P4 (T1: tuning plots use a hard-coded light Plotly template) | 0.30 | 0.30 | No evidence in this wave; T1 is in no cluster. | None gathered. The signals verifier did find server-set trace colours surviving the client theme on the three-table charts, which is a neighbouring mechanism on another tab and says nothing direct about T1. |
| P5 (each removal W1, K5, K6, M7, L2 has persisted keys, routes or tests that break if deleted naively) | 0.40 | 0.60 | STRONG (builder, W1): `builderDepth` is persisted in localStorage `workflow-storage` and a stored 3 changed the builder from 10 to 88 visible controls; 13 test files set or asserted the level; the Data tab chip and four command palette entries called the same setter. The moves W5, W6 and W7 also broke existing tests when done naively. WEAK (global, by analogy): dropping the four dead example entries breaks `pickOutcomeColumn.acceptance.test.ts` and `tests/test_sample_alias_route.py`. | In the same cluster `AutoBuildButton.tsx` and `PresetSelector.tsx` have no importer and no test, so deleting them breaks nothing. The wave-1 ledger records K6 as free of dependents (read, not re-verified). K5, M7 and L2 were not examined. |
| P6 (F1 is a real defect: the Feature Selection dataset picker cannot list saved datasets) | 0.45 | 0.45 | No evidence in this wave; F1 is in no cluster. | None gathered. |
| P7 (counter-prior to F3: deleting the row cap and timeout outright causes hangs/OOM) | 0.40 | 0.36 | WEAK (explore, neighbouring cap): Explore's silent 5,000-row head cap made the JODI sample read "5,000 rows" and stop at 2010-07 of 2024-06 with no notice, which shows the cost of a kept cap. After the explore change the 135,295-row file drew its first chart in 10.8 s in the verifier's run. That is the Explore endpoint, not the Feature Selection cap. The user decision on F3 overrides this prior whatever its value. | Load time and memory for Feature Selection without the cap were not measured in this wave. A culled explore plan was rejected because `Math.min(...array)` throws RangeError at 135,295 elements, so uncapped paths can fail in ways a cap hides. |
| P8 (at least 3 items are already fixed on the current branch) | 0.17 | 0.08 | STRONG, five clusters: no item was found fixed on the base. Every acceptance check written for the actionable items failed on the unchanged tree (global 6, builder 16, explore 12, reports 6); signals found S1 unfixed and two regressions from library changes #504 and #525. Zero items fixed against a claim of three or more. | Parts of items were already done: `theme/ipad.css:196` moved Classic toasts below the top bar, four of six `_md/__data` CSVs were bundled, the model/engine/step catalogues were in sync (one W12 sub-question), and R1's group selector, filter logic and group-scoped export existed. None of these makes a whole item "already fixed". |

### New hypotheses (not folded into the priors above)

| cluster | hypothesis | prior |
|---|---|---|
| global | During a workflow run, non-error toasts stay on screen until the run ends because the shell re-renders on each progress update and restarts the toast timer. | 0.20 |
| global | The user's window is at least about 1492 CSS px wide with the sidebar open, where the Data tab's three-column layout starts; a root-font zoom would not remove that split because the breakpoint is in px. | 0.25 |
| global | The two DataTables in `DataExplorationTab.tsx` not passed `compact` show the same two-line 65px date rows as the Data tab preview. | 0.25 |
| builder | The 0 ms history duration and the one-line Execution log have one cause: `handleStart` in `runExecution.ts` reads `executionStatus` from the render in which Start was pressed. | 0.25 |
| builder | `CodeExport.tsx` fails the same way as the live preview for multi-model workflows because it carries its own copy of the `WorkflowSet.from_cross(preprocessors=...)` line. | 0.25 |
| builder | Any in-flow panel that closes on outside pointer-down swallows the first click on every control below it; other anchored builder panels may share it. | 0.20 |
| builder | Removing the depth control leaves dead Expert-only branches in ModelManager, TuningConfigPanel, TrainTestSplitPanel and PipelineCanvas unless removed with it. | 0.20 |
| explore | JointPlotChart, RegressionPlotChart, ContourPlotChart, HexbinPlotChart and PairPlotChart also draw missing values as zero (code read, not executed). | 0.25 |
| explore | Other tabs that format dates with `new Date(x).toISOString().split('T')[0]` show dates one day early east of UTC. | 0.20 |
| explore | Any vintage table whose vintage column is auto-detected loses its date role on upload, so Backtest and Signals as-of flows also start without a date column. | 0.20 |
| explore | Part of what the layout notes describe on wide monitors is the 1536px content cap (`App.tsx:469`). | 0.15 |
| reports | Tile filters survive a change of active run (keyed by tile id), so a model filter from run A can empty the tiles of run B. | 0.25 |
| reports | Note R3 was written about the exported report: the PDF/print output is the static one. | 0.20 |
| reports | `ModelSummaryTable.tsx` and `WorkflowSetConfiguration.tsx` select store getter functions as `ReportTile.tsx` did and fail to refresh the same way. | 0.15 |
| signals | Text coloured with `--warning` or `--destructive` is under 4.5:1 in the light and BP presets wherever the dashboard uses it. | 0.25 |
| signals | Other dashboard services whose only end-to-end test is slow-marked have drifted from the library as the as-of service did. | 0.15 |
| signals | Other callers written against the pre-#504/#525 VintageCV behaviour are broken the same way (search found `asof_signal_service.py` as the only hit). | 0.08 |

## §2 Surviving change sets - ranked by fitness

One generation per cluster, three seeds each (minimal, literal, contract). Every survivor was refuted at least once by an independent check, repaired, and then confirmed on a second independent check. All five merged.

| rank | id | cluster | seed | fitness | final branch | repaired sha | merge | status |
|---|---|---|---|---|---|---|---|---|
| 1 | signals-g0-0 | signals | minimal | 21.14 | `evo/evo-notes-2026-11-w2/signals/signals-g0-0-r1` | ea37a54 | 28516bf | VERIFIED |
| 2 | explore-g0-2 | explore | contract | 21.00 | `evo/evo-notes-2026-11-w2/explore/explore-g0-2-r1` | 1cfda1f | cd6f4eb | VERIFIED |
| 3 | reports-g0-2 | reports | contract | 20.60 | `evo/evo-notes-2026-11-w2/reports/reports-g0-2-r1` | 5b58720 | a5e7249 | VERIFIED |
| 4 | builder-g0-1 | builder | literal | 17.70 | `evo/evo-notes-2026-11-w2/builder/builder-g0-1-r1` | 9443f27 | ffdfbd0 | VERIFIED |
| 5 | global-g0-0 | global | minimal | 16.05 | `evo/evo-notes-2026-11-w2/global/global-g0-0-r1` | e3f8a15 | 3ef54f0 | VERIFIED |

### 1. signals-g0-0 (S1)

Plan: bring the as-of service back in line with VintageCV and py_signals, and adapt server output in the two places the tab renders it.

- Refuted once (UX lens, STRONG) at 969a086 with all 13 acceptance checks passing: legend over the lines in "Divergence over time" (72x143 px overlap), heatmap x ticks clipped 80 px below the SVG with the axis title on top of them, the direction hit-rate table scrolling sideways at 1440 (933 px in 565 px), the three-table result lost on leaving the tab, near-black lines on the dark plot.
- Confirmed at ea37a54 (STRONG): all five gone in the verifier's own measurements; 13 acceptance checks, 9 backend acceptance tests, 158 vitest tests and 8 Playwright tests pass; `tsc -b` and eslint clean.
- Left open: in the light theme the three-table lines now use the dashboard series palette and measure 1.36 to 2.78 against white, all under 3:1 (a consequence of this diff). The direction table fits 1440 with zero slack in fallback fonts; not measured with the real fonts. Form inputs of the three-table run are empty after returning to the tab. The dark-contrast assertion in `e2e/signals-charts-fit.spec.ts` measures against black and overstates contrast (7.55 reported, 5.26 real).

### 2. explore-g0-2 (E1, E2, E4, E5, E6, M3; E3 proposal)

Plan: one shared scatter explorer, whole-file rows, as-of panels from the server.

- Refuted twice (STRONG) at 8b08799. UX lens: Explore scrolled sideways at 390 (`#main-content` 633 against 390) and chart drawing areas were 64 to 75 px; identical on the base, so unfixed, not introduced. Regression lens: Facet By = Year on `jodi_crude_production.csv` (23 years) drew one unfaceted plot with no message.
- Confirmed at 1cfda1f (STRONG): 390 px overflow gone, drawing areas 223 to 236 px, the over-limit facet shows a note; 17 Playwright tests pass.
- Left open: Box, Violin, Density, Strip and faceted Time Series at 390 px were not measured. Phone heatmap labels can collide (five duplicate pairs seen). The Model Details note for more than 20 years rests on code reading. Five vitest failures seen in that worktree belong to the reports acceptance files of another cluster and pass after integration.

### 3. reports-g0-2 (R1, R2, R3)

Plan: filters reach every tile, tiles name their group, three new templates, data tiles on every row, every chart drawn by Plotly.

- Refuted once (UX lens, STRONG) at bd45c45: at 390 px the correlation heatmap was a 70 px strip, two Top Correlations bars had no pair name, and the Durbin-Watson card on Residual Diagnostics headlined decision_tree 0.7017 as "lowest of 2 models" beside linear_reg tiles.
- Confirmed at 5b58720 (STRONG): heatmap plot area 202 x 271 px with all labels, six named bars, card reads 1.2457 linear_reg Algeria and follows the group selector.
- Left open: count cards (n_obs_train, n_obs_test, n_params) still say "lowest of N models"; the "Higher is better" checkbox has no effect on a Durbin-Watson card; tile header controls wrap at 390; the heatmap clears its new 200 px floor by 2 px.

### 4. builder-g0-1 (W1 to W12)

Plan: one fixed builder layout, a docked step library, always-shown Budget & safeguards in Execute, and a code preview whose script runs.

- Refuted twice (STRONG) at cf2c44a. Both lenses found the Recipe section clipping at 390 and 430 px so a step could not be removed, toggled or configured, and the library could not be closed; the regression lens showed `overflow-clip` removed the programmatic reach the base's `overflow-hidden` allowed. Also: Expected signs text cut off at 390, the "?" pop-out cut off above the viewport, header pills overlapping with touch.
- Confirmed at 9443f27 (STRONG): all four gone across 390 touch, 390 mouse and 430, light and dark; 120 tooltip placements inside the viewport; 16 acceptance checks, 634 related vitest tests and 79 Playwright tests pass. The verifier also ran 15 downloaded code-preview scripts unedited at cf2c44a, all exit 0.
- Left open: the docked library does not stick in the Spatial Hub shell. Stale comments still say "Guided" / "Expert depth" in six files. The branch deletes `builderDepth.test.ts` and removes three e2e tests that asserted the control W1 removes. Two phone-width issues predate the branch: the Step settings sheet draws the switch over the step name, and the collapsed Model section's quick-add row is clipped.

### 5. global-g0-0 (G1, G2, G4, G5; G3 proposal)

Plan: one sample catalogue from the server, a zoom select in the top bar, a one-column Data stage, compact capped toasts.

- Refuted three times (STRONG) at 7ac2f0f. Correctness and regression lenses: a bundled sample re-selected from Uploaded Files lost its declared roles (european_gas_demand came back as `temperature` with no group) because the `file.size === 0` branch was dead. UX lens: the new "Preview data" button pushed the roles header past the card at 390 and 430 (scrollWidth 498). Regression lens: zoom absent from the Spatial Hub, and 10/11px labels on Feature Selection ignored zoom.
- Confirmed at e3f8a15 (STRONG): reselect keeps roles on two round trips, no sideways scroll at 390/430, breadcrumb no longer cut, Feature Selection labels scale; 24 Playwright, 31 backend and 205 vitest tests pass.
- Left open: the Spatial Hub (default shell at `/`) still has no zoom control and ignores the stored level; scope is an open decision. `react-dashboard/docs/AUDIT_05_BACKEND.md` and `docs/react_model_dashboard_spec.md` still list `GET /data/samples` (not opened by the verifier). At 768 px in the dark theme at 100% the breadcrumb trail is now hidden.

### Integration

- Conflicts: one, in `react-dashboard/frontend/src/components/charts/FeatureCharts.tsx`. The reports and explore branches each added a `compact` prop to `CorrelationHeatmap`. Resolved to one layout: explore's colour bar above the grid, tight margins and no cell values above 6 variables; reports' `showValues` prop and `shortenLabels` helper at explore's 9-character budget. This behaviour was tested by neither branch on its own; both phone-width specs pass on the result (4 passed).
- Gates at 3ef54f0:

| gate | result | baseline |
|---|---|---|
| frontend `npm run build` (6144 MB heap) | exit 0 | passes with the same heap |
| frontend `npm run lint` | 0 errors, 37 warnings | 0 errors, 38 warnings |
| frontend `npm run test` | 292 files, 2857/2857 | 2561/2561 |
| `react-dashboard` pytest (`OMP_NUM_THREADS=2`, `-n 3`) | 1871 passed, 4 failed, 3 errors | 1832 passed, same 4 failures and the same collection error |
| library fast gate (`-m "not slow" -n auto`) | 14473 passed, 14 failed | 14473 passed, the same 14 |
| e2e `explore-phone-width` + `reports-narrow-tiles` after the conflict resolution | 4 passed | new specs |

- No regressions against the recorded baseline. No parked checks, no worktrees left.
- One operational finding: without `OMP_NUM_THREADS` the new `test_asof_signals.py::test_full_job_planted_vs_null` (slow-marked, 4 spawned workers) sat at 100% CPU for over 10 minutes and the run was killed after about 27 minutes; with `OMP_NUM_THREADS=2` the whole suite finishes in 2m38s.

## §3 Culled candidates

- global-g0-1 -> 15.05 -> zoom is a root-font-size scale mounted only in the Classic shell; the Spatial Hub never applies it, Plotly text and px tokens stay full size, CSS zoom was dropped on an untested claim, and no check exercises 110% or 125% against px-fixed containers.
- global-g0-2 -> 15.25 -> same rem-only "Zoom" with about 198 px chart font settings untouched and no Hub control; the toast stack-height check passes on arithmetic with about 20px to spare and its cap hides the oldest sticky error from the DOM.
- builder-g0-0 -> 16.35 -> leaves the tuned branch of the code generator broken (`tune_grid` without `param_info`, the random branch using an undefined `param_info`) while adding `finalize_workflow` lines after the point where those scripts stop; no planned test executes a tuned script.
- builder-g0-2 -> 15.90 -> the W3/W4 recipe layout fix was never run and only applies at studio widths of 880 px or more; it leans on a sticky pipeline plus an `overflow-clip` change on every section card that also makes the library's category rail slide under the header.
- explore-g0-0 -> 19.60 -> removes the `/data/explore` row cap without owning every row-level spread: `Math.min(...array)` throws RangeError at 135,295 elements, BoxPlotChart and ViolinPlotChart spread whole columns, and payload, memory and draw time were unmeasured.
- explore-g0-1 -> 18.00 -> the E5 date-role fix breaks vintage auto-detection (the vintage column gets no role and `AsOfCard` reads roles only), reproduced in a browser; passes 10 of 12 checks.
- reports-g0-0 -> 19.50 -> hand-builds about 14 Plotly figures where shared renderers exist (QQPlotChart, ACFPACFPlot, ModelComparisonHeatmap, the three EdaPanel charts), creating two implementations per chart and enlarging the `ReportTile.tsx` rewrite.
- reports-g0-1 -> 18.84 -> the same duplication at larger scale: about 17 new figure builders in a new file instead of registering the existing components for Q-Q, ACF and the three dataset charts.
- signals-g0-1 -> 20.95 -> the legend fix is split across server and client layers that undo each other on coarse-portrait devices, and the server half needs a plotly.py that accepts `legend.yref` while the pins only require `plotly>=5.0.0`; a rejection would fail the whole job after every fit.
- signals-g0-2 -> 19.55 -> patches the recommendation line by string prefix while `run_signals` still returns a verdict scored from a different horizon, so the summary card can still disagree with itself; only the as-of run moves to a store.

## §4 Calibration statement

**What was STRONG (executed and observed).**

- Every DONE item has acceptance checks that failed on the unchanged base and pass on the merged tree.
- Each of the five survivors was refuted at least once by an independent run in a real browser against a real backend on repo data, repaired, and re-measured by a second independent run. All eight refutations and all five confirmations are STRONG grade.
- The full gates at 3ef54f0 were run by the integrator and match the recorded baseline failure for failure.
- The posteriors for P1 (R1 half), P3 (G4, E1), P5 (W1) and P8 rest on measurements in the running app or executed tests.

**What was inferred.**

- The P3 upward nudges (signals MODERATE, reports WEAK) come from tabs the prior does not name.
- The P5 global row is an analogy from a removal outside the prior's item list.
- The P7 move is from a neighbouring cap on a different endpoint.
- P8's combined posterior of 0.08 is my combination of five cluster rows that each moved 0.01 to 0.05. No cluster stated a combined value. The reasoning is that five independent "nothing fixed" observations against a claim of three or more justify more than any single row; the exact number is a judgement.
- Several "left open" items rest on code reading: the Model Details facet note beyond 20 years, the count cards saying "lowest of N models", the stale docs content.

**What could not be verified.**

- P2, P4 and P6: no item bearing on them was in this wave. They stand at their priors.
- Nothing was run in Safari or on a real touch device; phone checks used Chromium viewports and touch emulation.
- Worktree pages rendered in fallback fonts. Zero-slack fits (the direction table at 1440, the reports heatmap 2 px above its floor) were not re-measured with the real fonts in the primary checkout.
- The Hugging Face Space was not checked for any change, including the extra bundled sample data (commodity_futures.csv is 14 MB in git).
- The slow-marked full as-of job test was not part of the fast gates; it ran only inside the `react-dashboard` suite with `OMP_NUM_THREADS=2`.
- The MQ decision (review the model coefficients panel) and the F3 decision (remove the Feature Selection cap and timeout) have no item in this wave's status table. Nothing in this ledger shows them done.
- The full Playwright suite was not run after integration, only the two specs touched by the conflict.

**Least-confident shipped change.** The merged `CorrelationHeatmap` compact layout in `FeatureCharts.tsx`. It is a hand resolution of two branches' competing `compact` props, in a file neither branch owned, and it changes what the reports tile shows (a horizontal colour bar, 9-character labels) from what the reports verifier confirmed. Two phone-width specs pass on it; nobody looked at the result in a browser at desktop width or in both themes after the merge. Second: the G1 zoom control, which scales rem text in the Classic shell only and leaves the default Spatial Hub shell and Plotly text unscaled while the item says "all pages".

**Did the priors hold?** Mixed, and mostly they were not tested.

- P5 was the one prior that moved up on direct evidence (0.40 to 0.60): W1 had all three kinds of dependent.
- P8 was contradicted: no item was already fixed.
- P3 weakened on its own named items: E1 and G4 each have a local cause. The mechanism it describes does exist on tabs it does not name.
- P1 moved down slightly: R1 only half fits.
- P7 moved 0.04 on indirect evidence and is overridden by the user decision anyway.
- P2, P4 and P6 were neither confirmed nor refuted.

No prior was simply confirmed.

## Open questions

Answered by a user decision in this run: W5 (name and grouping; whether the group starts collapsed is still open), GQ, F3, MQ.

1. G1: is "Zoom settings" an in-app display zoom in the top bar of every page (the reading the check pins), or the chart zoom/pan toolbar on every chart? If display zoom: which levels, should chart text scale too, and should the Spatial Hub shell carry it as well?
2. G2: are the "other datasets" the two unbundled `_md/__data` CSVs (European gas demand, 96k rows, 4.5 MB; commodities futures, 135k rows, 14 MB)? Is about 18.5 MB more in `backend/sample_data` and the Space image acceptable? Should the gdist vintage parquet or generator output be offered too?
3. G2: the Example Datasets list shows four placeholders with no data (walmart_sales, energy_demand, rossmann_store, m5_sales). Drop them, or back them with real data?
4. G3: is the separate Hugging Face recipe app wanted now, and with what scope, stack and visibility?
5. G4: at wide windows, should the preview and the column roles ever sit side by side?
6. G5: where should popup messages go, and should error messages stay until dismissed?
7. W1: once the Guided/Standard/Expert control is gone, which single layout stays: today's Guided or every panel open?
8. W3: was "Double click to remove recipe" the reproduced defect (two clicks needed with the library open), or a request for a new double-click gesture?
9. W5: should the "Prediction adjustments" group start collapsed? What should the clip/round/threshold block be called inside the group?
10. W6: with tuning off, should the budget input appear in Execute disabled, or only the two safeguard limits? Should Max Model Fits become a real cap or stay a warning?
11. W7: confirm the Split-panel checkbox is the one to remove and the Execute one stays.
12. W8: the group-prep defaults are shown enabled on a Standard fit that ignores them. Hide, disable, or leave?
13. W10: the AutoML one-click build (AutoBuildButton, PresetSelector, `/api/automl`) is mounted nowhere. Bring it back or delete it?
14. W10: should the AI wizard's model and step list be generated from the catalogue?
15. W11: for a model with exogenous predictors, should the generated script leave the forecast section out or build a future frame?
16. E1 layout: make the 240px control rail work (controls left, chart right) or drop it (controls above, chart full width)?
17. Wide monitors: page content is capped at 1536px on every tab. Lift the cap for Explore, everywhere, or keep it?
18. Explore row cap: remove outright, or keep a cap with an even sample and a visible "showing N of M rows" note?
19. E5: which view of "relationships over as-of date": one panel per snapshot, a slider or animation, or a line of correlation / slope against as-of date? How many as-of dates by default?
20. LOWESS: compute a real locally weighted regression, or rename the current smoother "Moving average"?
21. M3: in Model Details, limit X and Y to fitted, actuals and residuals, or also offer predictors? Keep the Perfect Fit line and colour by year as default?
22. E3: confirm trelliscope stays outside the dashboard, and whether it is a notebook, a standalone viewer or an export from Explore.
23. E4: is a Pair Plot card the relationship plot wanted first, ahead of a lagged cross-correlation view and click-through from the correlation matrix?
24. R3 scope: does "interactive" also cover report tables (sorting, search) and the exported file?
25. HTML export: should it reproduce the report the user built and follow the app theme, or stay a whole-job snapshot?
26. R2: are other templates wanted (tuning, backtest, signals)? Those need new tile types.
27. All Groups on a grouped run: one line per group, small multiples, or ask the reader to pick? Should metric cards show the best group by name or an average?
28. SHAP Summary tile: render real SHAP values (needs the shap package on the server) or remove the tile type?
29. Panel candidate in the as-of workflow: drop it, replace it with a model that fits this data, or keep it and report the folds it could not fit?
30. As-of upload with a file that already carries as-of dates: use the file's own releases as vintages, or keep the current behaviour and state that the as-of column is not used?
31. As-of upload driver columns: add a way to pick drivers or name columns to leave out?
32. The per-plant validation result is computed but never shown, and reads VALID on the null forward curve. Show it with that caveat, or stop computing it?
33. Should the three-table Signals result persist across tab changes as the as-of run does? (The merged signals change now keeps it; the form inputs are not restored.)
34. Warning and error text in the light and BP presets is under 4.5:1. Fix the theme tokens in this wave?

Raised by verification, not in the list above:

35. Light theme, three-table Signals charts: the series palette measures 1.36 to 2.78 against white. Accept as the dashboard-wide palette, or give those charts darker light-theme colours?
36. Count metric cards (n_obs_train, n_obs_test, n_params) say "lowest of N models". Treat as Durbin-Watson was?

## Proposal paths

1. `/home/user/py-tidymodels2/.claude_plans/evo-notes-2026-11-w2/proposals/global.md` covers G3, G2a, G4a, G4b and G5a. Decisions needed (12): G3 Space or in-dashboard page or both in sequence; G3 React or Streamlit; G3 first-version scope; G3 template export/import by JSON file; G3 Space name and visibility; G2a as-of example dataset (one plant or both, bundled or generated); G2a whether vintage role detection is a defect in its own right; G4a preview under the roles card with a "Preview data" button; G4a "Advanced: All Column Roles" closed by default; G4a side by side above about 2,100px; G4b shorter drop-zone wording and a one-row upload card; G5a wording of the "Sample dataset unavailable" message.
2. `/home/user/py-tidymodels2/.claude_plans/evo-notes-2026-11-w2/proposals/explore.md` covers E3 and nine deferred findings (E1b, E2a to E2d, E4a to E4c, E5c). Decisions needed (10): E1b page width cap; E2a facet limit message, marking or paging; E2b hover fields; E2c pooled or per-group fit; E2d default point colour; E3 where trelliscope lives and where py-trelliscope2 installs from; E4a click-through from correlations; E4b lag control or cross-correlation card; E4c delete or wire in CorrelationPairsChart; E5c summary line across as-of dates.

Progress notes in the same folder: `explore-g0-2.md`, `global-g0-0.md`.
